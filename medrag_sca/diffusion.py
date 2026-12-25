from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Tuple, Union

import numpy as np

from .config import Config, MODALITY_ORDER, MODALITY_TO_INDEX, normalize_modality
from .protocol import (
    ProtocolConditioner,
    ProtocolGraph,
    hinge_protocol_loss_torch,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

try:
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
except ImportError:
    ControlNetModel = None
    DDIMScheduler = None
    StableDiffusionPipeline = None
    UNet2DConditionModel = None


@dataclass
class DiffusionOutput:
    image: np.ndarray
    guidance_steps_applied: List[int] = field(default_factory=list)
    loss_trajectory: List[float] = field(default_factory=list)
    context_embedding_shape: Tuple[int, ...] = ()
    backend: str = "conditional_diffusion_unet"
    sigma_used: float = 0.0


class DiffusionSynthesizer(Protocol):
    def synthesize(
        self,
        source_image: np.ndarray,
        source_mod: str,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        base_prompt: str,
        conditioner: ProtocolConditioner,
        excluded_regions: Optional[Iterable[str]] = None,
    ) -> DiffusionOutput:
        ...

    def inpaint(
        self,
        current_image: np.ndarray,
        target_mask: np.ndarray,
        source_image: np.ndarray,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        evolved_prompt: str,
        conditioner: ProtocolConditioner,
        round_idx: int,
        excluded_regions: Optional[Iterable[str]] = None,
    ) -> DiffusionOutput:
        ...


def cosine_beta_schedule(num_timesteps: int, s: float = 0.008) -> np.ndarray:
    steps = int(num_timesteps) + 1
    x = np.linspace(0.0, float(num_timesteps), steps, dtype=np.float64)
    alphas_cumprod = np.cos(((x / float(num_timesteps)) + s) / (1.0 + s) * (np.pi / 2.0)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 1e-4, 0.999).astype(np.float32)


def _require_torch(component: str) -> None:
    if torch is None or nn is None or F is None:
        raise ImportError(
            f"{component} requires PyTorch. Install with: pip install torch"
        )


def expand_unet_conv_in_for_source_concat(unet: "nn.Module", extra_channels: int = 4) -> "nn.Module":
    _require_torch("expand_unet_conv_in_for_source_concat")
    old_conv = unet.conv_in
    in_ch = int(old_conv.in_channels)
    new_in_ch = in_ch + int(extra_channels)
    new_conv = nn.Conv2d(
        new_in_ch,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
    ).to(device=old_conv.weight.device, dtype=old_conv.weight.dtype)
    with torch.no_grad():
        new_conv.weight[:, :in_ch].copy_(old_conv.weight)
        new_conv.weight[:, in_ch:].zero_()
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    unet.conv_in = new_conv
    if hasattr(unet, "register_to_config"):
        unet.register_to_config(in_channels=new_in_ch)
    elif hasattr(unet, "config") and isinstance(unet.config, dict) and "in_channels" in unet.config:
        unet.config["in_channels"] = new_in_ch
    return unet


def predict_x0_from_model_output(
    latents: "torch.Tensor",
    model_output: "torch.Tensor",
    alpha_bar_t: "torch.Tensor",
    prediction_type: str = "epsilon",
) -> "torch.Tensor":
    sqrt_ab = torch.sqrt(alpha_bar_t).clamp(min=1e-4)
    sqrt_1m_ab = torch.sqrt((1.0 - alpha_bar_t).clamp(min=0.0))
    pred_type = str(prediction_type or "epsilon").lower()
    if pred_type == "v_prediction":
        return sqrt_ab * latents - sqrt_1m_ab * model_output
    if pred_type == "sample":
        return model_output
    return (latents - sqrt_1m_ab * model_output) / sqrt_ab


if nn is not None:
    def _group_norm(channels: int) -> nn.GroupNorm:
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return nn.GroupNorm(groups, channels)
        return nn.GroupNorm(1, channels)


    class SinusoidalTimeEmbedding(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = int(dim)

        def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(half, device=timesteps.device, dtype=torch.float32)
                / max(half - 1, 1)
            )
            args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
            if self.dim % 2 == 1:
                emb = F.pad(emb, (0, 1))
            return emb


    class FiLMResBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
            super().__init__()
            self.norm1 = _group_norm(in_channels)
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.cond_proj = nn.Linear(cond_dim, out_channels * 2)
            self.norm2 = _group_norm(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            self.skip = (
                nn.Conv2d(in_channels, out_channels, kernel_size=1)
                if in_channels != out_channels
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
            h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            h = self.conv2(F.silu(h))
            return h + self.skip(x)


    class MidSelfAttention(nn.Module):
        def __init__(self, channels: int, num_heads: int = 4) -> None:
            super().__init__()
            self.norm = _group_norm(channels)
            self.num_heads = num_heads if channels % num_heads == 0 else 1
            self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
            self.proj = nn.Conv2d(channels, channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            n = h * w
            qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, c // self.num_heads, n)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            scale = (c // self.num_heads) ** -0.5
            attn = torch.softmax(torch.einsum("bhdn,bhdm->bhnm", q, k) * scale, dim=-1)
            out = torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(b, c, h, w)
            return x + self.proj(out)


    class ConditionalDiffusionUNet(nn.Module):
        def __init__(
            self,
            base_channels: int = 32,
            context_dim: int = 768,
            num_modalities: int = len(MODALITY_ORDER),
        ) -> None:
            super().__init__()
            c1 = int(base_channels)
            c2 = c1 * 2
            c3 = c1 * 4
            cond_dim = c1 * 4

            self.base_channels = c1
            self.context_dim = int(context_dim)
            self.num_modalities = int(num_modalities)

            self.time_mlp = nn.Sequential(
                SinusoidalTimeEmbedding(c1),
                nn.Linear(c1, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            self.mod_emb = nn.Embedding(self.num_modalities, cond_dim)
            self.context_proj = nn.Sequential(
                nn.Linear(self.context_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )

            self.in_conv = nn.Conv2d(2, c1, kernel_size=3, padding=1)

            self.enc1 = FiLMResBlock(c1, c1, cond_dim)
            self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
            self.enc2 = FiLMResBlock(c2, c2, cond_dim)
            self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

            self.mid1 = FiLMResBlock(c3, c3, cond_dim)
            self.mid_attn = MidSelfAttention(c3, num_heads=4)
            self.mid2 = FiLMResBlock(c3, c3, cond_dim)

            self.up2 = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
            self.dec2 = FiLMResBlock(c2 + c2, c2, cond_dim)
            self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
            self.dec1 = FiLMResBlock(c1 + c1, c1, cond_dim)

            self.out_norm = _group_norm(c1)
            self.out_conv = nn.Conv2d(c1, 1, kernel_size=3, padding=1)

        def _pool_context(self, context: Optional[torch.Tensor], batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            if context is None:
                return torch.zeros((batch, self.context_dim), device=device, dtype=dtype)
            ctx = context.to(device=device, dtype=dtype)
            if ctx.ndim == 1:
                ctx = ctx.unsqueeze(0)
            elif ctx.ndim == 3:
                ctx = ctx.mean(dim=1)
            elif ctx.ndim == 2 and ctx.shape[0] != batch:
                ctx = ctx.mean(dim=0, keepdim=True)
            if ctx.shape[0] == 1 and batch > 1:
                ctx = ctx.expand(batch, -1)
            if ctx.shape[-1] < self.context_dim:
                ctx = F.pad(ctx, (0, self.context_dim - ctx.shape[-1]))
            elif ctx.shape[-1] > self.context_dim:
                ctx = ctx[:, : self.context_dim]
            return ctx

        def forward(
            self,
            x_t: torch.Tensor,
            x_src: torch.Tensor,
            timesteps: torch.Tensor,
            target_mod_idx: torch.Tensor,
            context_emb: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            b, _, h, w = x_t.shape
            pad_h = (4 - h % 4) % 4
            pad_w = (4 - w % 4) % 4
            if pad_h > 0 or pad_w > 0:
                x_t = F.pad(x_t, (0, pad_w, 0, pad_h), mode="reflect")
                x_src = F.pad(x_src, (0, pad_w, 0, pad_h), mode="reflect")

            ctx = self._pool_context(context_emb, b, x_t.device, x_t.dtype)
            cond = (
                self.time_mlp(timesteps)
                + self.mod_emb(target_mod_idx.long().to(x_t.device))
                + self.context_proj(ctx)
            )

            inp = torch.cat([x_t, x_src], dim=1)
            h0 = self.in_conv(inp)
            e1 = self.enc1(h0, cond)
            e2 = self.enc2(self.down1(e1), cond)
            m = self.mid1(self.down2(e2), cond)
            m = self.mid_attn(m)
            m = self.mid2(m, cond)

            u2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat([self.up2(u2), e2], dim=1), cond)
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dec1(torch.cat([self.up1(u1), e1], dim=1), cond)

            out = self.out_conv(F.silu(self.out_norm(d1)))
            if pad_h > 0 or pad_w > 0:
                out = out[:, :, :h, :w]
            return out
else:
    SinusoidalTimeEmbedding = None
    FiLMResBlock = None
    MidSelfAttention = None
    ConditionalDiffusionUNet = None


class ConditionalDiffusionSynthesizer:
    def __init__(
        self,
        config: Optional[Config] = None,
        model: Optional["ConditionalDiffusionUNet"] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        apply_initial_guidance: bool = True,
        backprop_through_unet: bool = True,
    ) -> None:
        _require_torch("ConditionalDiffusionSynthesizer")
        self.config = config or Config()
        self.device = torch.device(self.config.device)
        self.apply_initial_guidance = bool(apply_initial_guidance)
        self.backprop_through_unet = bool(backprop_through_unet)

        self.num_timesteps = int(self.config.diffusion_timesteps)
        betas = cosine_beta_schedule(self.num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        self.betas = torch.from_numpy(betas).to(self.device)
        self.alphas = torch.from_numpy(alphas.astype(np.float32)).to(self.device)
        self.alphas_cumprod = torch.from_numpy(alphas_cumprod.astype(np.float32)).to(self.device)

        if model is not None:
            self.model = model.to(self.device)
        else:
            gen_state = torch.random.get_rng_state()
            torch.manual_seed(self.config.seed)
            try:
                self.model = ConditionalDiffusionUNet(
                    base_channels=self.config.diffusion_base_channels,
                    context_dim=self.config.diffusion_context_dim,
                ).to(self.device)
            finally:
                torch.random.set_rng_state(gen_state)

        ckpt = checkpoint_path or self.config.diffusion_checkpoint
        if ckpt is not None and Path(ckpt).exists():
            self.load_checkpoint(ckpt)

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "base_channels": self.model.base_channels,
            "context_dim": self.model.context_dim,
            "num_timesteps": self.num_timesteps,
        }
        torch.save(payload, str(p))
        return p

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        ckpt = torch.load(str(path), map_location=self.device)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            base_ch = int(ckpt.get("base_channels", self.model.base_channels))
            ctx_dim = int(ckpt.get("context_dim", self.model.context_dim))
            if base_ch != self.model.base_channels or ctx_dim != self.model.context_dim:
                self.model = ConditionalDiffusionUNet(
                    base_channels=base_ch,
                    context_dim=ctx_dim,
                ).to(self.device)
            if "num_timesteps" in ckpt and int(ckpt["num_timesteps"]) != self.num_timesteps:
                self.num_timesteps = int(ckpt["num_timesteps"])
                betas = cosine_beta_schedule(self.num_timesteps)
                alphas = 1.0 - betas
                self.betas = torch.from_numpy(betas).to(self.device)
                self.alphas = torch.from_numpy(alphas.astype(np.float32)).to(self.device)
                self.alphas_cumprod = torch.from_numpy(np.cumprod(alphas, axis=0).astype(np.float32)).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"])
        else:
            self.model.load_state_dict(ckpt)
        self.model.eval()

    @staticmethod
    def _to_model_range(img: np.ndarray) -> "torch.Tensor":
        arr = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
        return torch.from_numpy(arr * 2.0 - 1.0).unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _to_image_range(tensor: "torch.Tensor") -> "torch.Tensor":
        return ((tensor + 1.0) * 0.5).clamp(0.0, 1.0)

    def _build_ddim_schedule(self, t_start: int, num_steps: int) -> List[int]:
        steps = max(1, min(int(num_steps), t_start + 1))
        ts = np.linspace(t_start, 0, steps, dtype=np.int64)
        unique_desc: List[int] = []
        for t in ts.tolist():
            if not unique_desc or unique_desc[-1] != t:
                unique_desc.append(t)
        if unique_desc[-1] != 0:
            unique_desc.append(0)
        return unique_desc

    def _run_ddim_loop(
        self,
        source_image: np.ndarray,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        context_emb: "torch.Tensor",
        num_steps: int,
        sigma: float,
        apply_guidance: bool,
        known_image: Optional[np.ndarray] = None,
        target_mask: Optional[np.ndarray] = None,
        excluded_regions: Optional[Iterable[str]] = None,
        round_seed_offset: int = 0,
    ) -> Tuple[np.ndarray, List[int], List[float]]:
        self.model.eval()
        mod_idx = MODALITY_TO_INDEX[normalize_modality(target_mod)]
        mod_tensor = torch.tensor([mod_idx], dtype=torch.long, device=self.device)

        x_src = self._to_model_range(source_image).to(self.device)
        ctx = context_emb.to(self.device)
        torch_masks = {
            k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(self.device)
            for k, v in masks.items()
        }

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.config.seed + 131 * int(round_seed_offset))

        preserve_known = known_image is not None and target_mask is not None
        if preserve_known:
            x_known = self._to_model_range(known_image).to(self.device)
            x_known_01 = self._to_image_range(x_known).squeeze(0).squeeze(0)
            m_target = torch.from_numpy((np.asarray(target_mask) > 0.5).astype(np.float32)).to(self.device)
            m_target_4d = m_target.unsqueeze(0).unsqueeze(0)
            t_start = max(1, min(self.num_timesteps - 1, int(round(float(np.clip(sigma, 0.05, 1.0)) * (self.num_timesteps - 1)))))
            ab_start = self.alphas_cumprod[t_start]
            init_noise = torch.randn(x_src.shape, generator=gen, dtype=torch.float32).to(self.device)
            x_t = torch.sqrt(ab_start) * x_known + torch.sqrt(1.0 - ab_start) * init_noise
        else:
            x_known = None
            x_known_01 = None
            m_target = (torch.from_numpy(np.asarray(source_image, dtype=np.float32)).to(self.device) > 0.02).float()
            m_target_4d = m_target.unsqueeze(0).unsqueeze(0)
            t_start = self.num_timesteps - 1
            x_t = torch.randn(x_src.shape, generator=gen, dtype=torch.float32).to(self.device)

        schedule = self._build_ddim_schedule(t_start=t_start, num_steps=num_steps)
        guidance_steps: List[int] = []
        loss_trajectory: List[float] = []
        every = max(1, int(self.config.grad_guidance_every))

        for step_idx, t_int in enumerate(schedule):
            step_num = step_idx + 1
            t_tensor = torch.tensor([t_int], dtype=torch.long, device=self.device)
            ab_t = self.alphas_cumprod[t_int]
            sqrt_ab_t = torch.sqrt(ab_t).clamp(min=1e-4)
            sqrt_1m_ab_t = torch.sqrt((1.0 - ab_t).clamp(min=1e-6))

            do_guidance = apply_guidance and len(graph) > 0 and (step_num % every == 0)
            if do_guidance:
                x_var = x_t.detach().clone().requires_grad_(True)
                if self.backprop_through_unet:
                    eps_pred = self.model(x_var, x_src, t_tensor, mod_tensor, ctx)
                else:
                    with torch.no_grad():
                        eps_pred = self.model(x_var, x_src, t_tensor, mod_tensor, ctx)
                x0_pred = ((x_var - sqrt_1m_ab_t * eps_pred) / sqrt_ab_t).clamp(-1.0, 1.0)
                x0_01 = self._to_image_range(x0_pred).squeeze(0).squeeze(0)
                x0_eval = (
                    m_target * x0_01 + (1.0 - m_target) * x_known_01
                    if preserve_known and x_known_01 is not None
                    else x0_01
                )
                loss = hinge_protocol_loss_torch(
                    image_tensor=x0_eval,
                    masks=torch_masks,
                    graph=graph,
                    excluded_regions=excluded_regions,
                )
                loss_val = float(loss.detach().item())
                loss_trajectory.append(loss_val)
                guidance_steps.append(step_num)

                if loss_val > 1e-6:
                    grad_x = torch.autograd.grad(loss, x_var, create_graph=False)[0]
                    grad_masked = grad_x * m_target_4d
                    max_abs = float(grad_masked.abs().max().detach().item())
                    if max_abs > 1e-10:
                        step_lr = self.config.grad_guidance_scale * (0.7 + float(sigma)) * min(loss_val, 1.5)
                        delta = step_lr * (grad_masked / max_abs)
                        x0_pred = (x0_pred.detach() - delta).clamp(-1.0, 1.0)
                        eps_pred = ((x_t.detach() - sqrt_ab_t * x0_pred) / sqrt_1m_ab_t).detach()
                    else:
                        x0_pred = x0_pred.detach()
                        eps_pred = eps_pred.detach()
                else:
                    x0_pred = x0_pred.detach()
                    eps_pred = eps_pred.detach()
            else:
                with torch.no_grad():
                    eps_pred = self.model(x_t, x_src, t_tensor, mod_tensor, ctx)
                    x0_pred = ((x_t - sqrt_1m_ab_t * eps_pred) / sqrt_ab_t).clamp(-1.0, 1.0)

            if step_idx + 1 < len(schedule):
                t_prev = schedule[step_idx + 1]
                ab_prev = self.alphas_cumprod[t_prev]
                sqrt_ab_prev = torch.sqrt(ab_prev)
                sqrt_1m_ab_prev = torch.sqrt((1.0 - ab_prev).clamp(min=0.0))
                x_prev_unknown = sqrt_ab_prev * x0_pred + sqrt_1m_ab_prev * eps_pred

                if preserve_known and x_known is not None:
                    if t_prev > 0:
                        known_noise = torch.randn(x_known.shape, generator=gen, dtype=torch.float32).to(self.device)
                        x_prev_known = sqrt_ab_prev * x_known + sqrt_1m_ab_prev * known_noise
                    else:
                        x_prev_known = x_known
                    x_t = m_target_4d * x_prev_unknown + (1.0 - m_target_4d) * x_prev_known
                else:
                    x_t = x_prev_unknown
            else:
                x_t = x0_pred

        out_01 = self._to_image_range(x_t).squeeze(0).squeeze(0)
        if preserve_known and x_known_01 is not None:
            out_01 = m_target * out_01 + (1.0 - m_target) * x_known_01
        return out_01.detach().cpu().numpy().astype(np.float32), guidance_steps, loss_trajectory

    def synthesize(
        self,
        source_image: np.ndarray,
        source_mod: str,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        base_prompt: str,
        conditioner: ProtocolConditioner,
        excluded_regions: Optional[Iterable[str]] = None,
    ) -> DiffusionOutput:
        context = conditioner.compute_context(
            base_prompt=base_prompt,
            graph=graph,
            lambda_cond=self.config.lambda_cond,
            as_torch=True,
        )
        ctx_tensor = (
            context
            if isinstance(context, torch.Tensor)
            else torch.as_tensor(context, dtype=torch.float32, device=self.device)
        )
        img, guidance_steps, loss_traj = self._run_ddim_loop(
            source_image=source_image,
            target_mod=target_mod,
            masks=masks,
            graph=graph,
            context_emb=ctx_tensor,
            num_steps=self.config.initial_denoise_steps,
            sigma=1.0,
            apply_guidance=self.apply_initial_guidance,
            known_image=None,
            target_mask=None,
            excluded_regions=excluded_regions,
            round_seed_offset=0,
        )
        return DiffusionOutput(
            image=img,
            guidance_steps_applied=guidance_steps,
            loss_trajectory=loss_traj,
            context_embedding_shape=tuple(ctx_tensor.shape),
            backend="conditional_diffusion_unet_ddim",
            sigma_used=1.0,
        )

    def inpaint(
        self,
        current_image: np.ndarray,
        target_mask: np.ndarray,
        source_image: np.ndarray,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        evolved_prompt: str,
        conditioner: ProtocolConditioner,
        round_idx: int,
        excluded_regions: Optional[Iterable[str]] = None,
    ) -> DiffusionOutput:
        sigma_k = self.config.adaptive_sigma(round_idx)
        context = conditioner.compute_context(
            base_prompt=evolved_prompt,
            graph=graph,
            lambda_cond=self.config.lambda_cond,
            as_torch=True,
        )
        ctx_tensor = (
            context
            if isinstance(context, torch.Tensor)
            else torch.as_tensor(context, dtype=torch.float32, device=self.device)
        )
        img, guidance_steps, loss_traj = self._run_ddim_loop(
            source_image=source_image,
            target_mod=target_mod,
            masks=masks,
            graph=graph,
            context_emb=ctx_tensor,
            num_steps=self.config.repaint_steps,
            sigma=sigma_k,
            apply_guidance=True,
            known_image=current_image,
            target_mask=target_mask,
            excluded_regions=excluded_regions,
            round_seed_offset=round_idx,
        )
        return DiffusionOutput(
            image=img,
            guidance_steps_applied=guidance_steps,
            loss_trajectory=loss_traj,
            context_embedding_shape=tuple(ctx_tensor.shape),
            backend="conditional_diffusion_unet_repaint",
            sigma_used=sigma_k,
        )


class StableDiffusionV21Synthesizer:
    def __init__(
        self,
        config: Optional[Config] = None,
        model_id: Optional[str] = None,
        finetuned_unet_path: Optional[str] = None,
        lora_weights_path: Optional[str] = None,
        controlnet_path: Optional[str] = None,
        source_conditioning: Optional[str] = None,
        allow_unfinetuned_sd: Optional[bool] = None,
        guidance_scale_cfg: Optional[float] = None,
        dtype: Optional["torch.dtype"] = None,
    ) -> None:
        if StableDiffusionPipeline is None or DDIMScheduler is None or torch is None:
            raise ImportError(
                "StableDiffusionV21Synthesizer requires 'torch' and 'diffusers'. "
                "Install with: pip install torch diffusers transformers accelerate"
            )
        self.config = config or Config()
        self.model_id = model_id or self.config.sd_model_id
        self.finetuned_unet_path = finetuned_unet_path or self.config.finetuned_unet_path
        self.lora_weights_path = lora_weights_path or self.config.lora_weights_path
        self.controlnet_path = controlnet_path or self.config.controlnet_path
        self.source_conditioning = (source_conditioning or self.config.sd_source_conditioning).lower()
        allow_raw = (
            self.config.allow_unfinetuned_sd
            if allow_unfinetuned_sd is None
            else bool(allow_unfinetuned_sd)
        )

        has_medical_weights = any(
            p is not None for p in (self.finetuned_unet_path, self.lora_weights_path, self.controlnet_path)
        )
        if not has_medical_weights and not allow_raw:
            raise RuntimeError(
                "Refusing to run un-finetuned natural-image Stable Diffusion v2.1 for cross-modality MRI synthesis. "
                "Provide 'finetuned_unet_path', 'lora_weights_path', or 'controlnet_path' trained on paired MRI data "
                "(see medrag_sca.train.train_sd21_brats), or explicitly pass allow_unfinetuned_sd=True for debugging."
            )
        if not has_medical_weights:
            warnings.warn(
                "Running un-finetuned Stable Diffusion v2.1 without BraTS medical weights or ControlNet; "
                "outputs will not preserve clinical brain MRI anatomy.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.guidance_scale_cfg = float(
            self.config.sd_guidance_scale if guidance_scale_cfg is None else guidance_scale_cfg
        )
        self.device = torch.device(self.config.device)
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)

        self.pipe = StableDiffusionPipeline.from_pretrained(self.model_id, torch_dtype=self.dtype)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.controlnet = None

        if self.finetuned_unet_path is not None:
            unet_path = Path(self.finetuned_unet_path)
            if unet_path.is_dir() and UNet2DConditionModel is not None:
                self.pipe.unet = UNet2DConditionModel.from_pretrained(str(unet_path), torch_dtype=self.dtype)
            elif unet_path.is_file():
                state = torch.load(str(unet_path), map_location="cpu")
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                conv_w = state.get("conv_in.weight")
                if conv_w is not None and conv_w.shape[1] == 8 and self.pipe.unet.conv_in.in_channels == 4:
                    expand_unet_conv_in_for_source_concat(self.pipe.unet, extra_channels=4)
                self.pipe.unet.load_state_dict(state, strict=False)
            else:
                raise FileNotFoundError(f"Fine-tuned UNet path not found: {unet_path}")

        if self.lora_weights_path is not None:
            lora_dir = Path(self.lora_weights_path)
            conv_in_ckpt = lora_dir / "conv_in.pt"
            if conv_in_ckpt.is_file():
                conv_state = torch.load(str(conv_in_ckpt), map_location="cpu")
                if (
                    isinstance(conv_state, dict)
                    and "weight" in conv_state
                    and conv_state["weight"].shape[1] == 8
                    and int(self.pipe.unet.conv_in.in_channels) == 4
                ):
                    expand_unet_conv_in_for_source_concat(self.pipe.unet, extra_channels=4)
                self.pipe.unet.conv_in.load_state_dict(conv_state)
            self.pipe.load_lora_weights(self.lora_weights_path)

        if self.controlnet_path is not None and ControlNetModel is not None:
            self.controlnet = ControlNetModel.from_pretrained(
                self.controlnet_path, torch_dtype=self.dtype
            ).to(self.device)
            self.controlnet.eval()

        self.use_source_concat = int(self.pipe.unet.conv_in.in_channels) == 8
        self.pipe = self.pipe.to(self.device)
        self.pipe.vae.requires_grad_(False).eval()
        self.pipe.unet.requires_grad_(False).eval()
        self.pipe.text_encoder.requires_grad_(False).eval()
        if self.controlnet is not None:
            self.controlnet.requires_grad_(False).eval()
        self.pipe.set_progress_bar_config(disable=True)

    def _encode_prompt_clip(self, text: str) -> "torch.Tensor":
        tokens = self.pipe.tokenizer(
            [text],
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            return self.pipe.text_encoder(tokens.input_ids.to(self.device))[0]

    def _compute_protocol_embeds(self, base_prompt: str, graph: ProtocolGraph) -> "torch.Tensor":
        c_base = self._encode_prompt_clip(base_prompt)
        if len(graph) == 0 or self.config.lambda_cond == 0.0:
            return c_base
        proto_embeds = [self._encode_prompt_clip(c.prompt_text()) for c in graph.constraints]
        proto_mean = torch.stack(proto_embeds, dim=0).mean(dim=0)
        return c_base + float(self.config.lambda_cond) * proto_mean

    def _image_to_rgb512(self, image: np.ndarray) -> "torch.Tensor":
        arr = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        rgb = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
        rgb = F.interpolate(rgb, size=(512, 512), mode="bilinear", align_corners=False)
        return rgb.to(device=self.device, dtype=self.dtype)

    def _image_to_latents(self, image: np.ndarray) -> "torch.Tensor":
        rgb = self._image_to_rgb512(image) * 2.0 - 1.0
        with torch.no_grad():
            latents = self.pipe.vae.encode(rgb).latent_dist.mean * self.pipe.vae.config.scaling_factor
        return latents

    def _latents_to_image(self, latents: "torch.Tensor", out_shape: Tuple[int, int]) -> "torch.Tensor":
        decoded = self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor).sample
        decoded = ((decoded + 1.0) / 2.0).clamp(0.0, 1.0).mean(dim=1, keepdim=True)
        return F.interpolate(decoded, size=out_shape, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)

    def _run_latent_loop(
        self,
        init_image: np.ndarray,
        source_image: np.ndarray,
        prompt: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        num_steps: int,
        sigma: float,
        target_mask: Optional[np.ndarray] = None,
        excluded_regions: Optional[Iterable[str]] = None,
        round_seed_offset: int = 0,
    ) -> DiffusionOutput:
        h, w = init_image.shape
        cond_embeds = self._compute_protocol_embeds(prompt, graph)
        uncond_embeds = self._encode_prompt_clip("")
        prompt_embeds = torch.cat([uncond_embeds, cond_embeds], dim=0)

        self.pipe.scheduler.set_timesteps(num_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps

        z_src = self._image_to_latents(source_image)
        z_known = self._image_to_latents(init_image)
        control_cond = self._image_to_rgb512(source_image) if self.controlnet is not None else None

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(self.config.seed) + 131 * int(round_seed_offset))

        if target_mask is None and (self.use_source_concat or self.controlnet is not None):
            active_timesteps = timesteps
            latents = torch.randn(z_src.shape, generator=gen, dtype=z_src.dtype).to(self.device)
        else:
            start_idx = max(0, int((1.0 - np.clip(sigma, 0.05, 1.0)) * len(timesteps)))
            active_timesteps = timesteps[start_idx:]
            init_noise = torch.randn(z_known.shape, generator=gen, dtype=z_known.dtype).to(self.device)
            latents = self.pipe.scheduler.add_noise(z_known, init_noise, active_timesteps[0])

        mask_lat = None
        if target_mask is not None:
            m_t = torch.from_numpy((np.asarray(target_mask) > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
            mask_lat = F.interpolate(m_t, size=latents.shape[-2:], mode="nearest").to(
                device=self.device, dtype=self.dtype
            )

        guidance_steps: List[int] = []
        loss_traj: List[float] = []
        every = max(1, int(self.config.grad_guidance_every))

        do_cfg = self.guidance_scale_cfg > 1.0
        for step_idx, t in enumerate(active_timesteps):
            step_num = step_idx + 1
            scaled_lat = self.pipe.scheduler.scale_model_input(latents, t)
            if do_cfg:
                if self.use_source_concat:
                    uncond_in = torch.cat([scaled_lat, torch.zeros_like(z_src)], dim=1)
                    cond_in = torch.cat([scaled_lat, z_src], dim=1)
                    unet_in = torch.cat([uncond_in, cond_in], dim=0)
                else:
                    unet_in = torch.cat([scaled_lat, scaled_lat], dim=0)
                step_embeds = prompt_embeds
            else:
                unet_in = torch.cat([scaled_lat, z_src], dim=1) if self.use_source_concat else scaled_lat
                step_embeds = cond_embeds

            with torch.no_grad():
                down_res = None
                mid_res = None
                if self.controlnet is not None and control_cond is not None:
                    ctrl_in = torch.cat([scaled_lat, scaled_lat], dim=0) if do_cfg else scaled_lat
                    ctrl_img = torch.cat([control_cond, control_cond], dim=0) if do_cfg else control_cond
                    down_res, mid_res = self.controlnet(
                        ctrl_in,
                        t,
                        encoder_hidden_states=step_embeds,
                        controlnet_cond=ctrl_img,
                        return_dict=False,
                    )
                noise_pred = self.pipe.unet(
                    unet_in,
                    t,
                    encoder_hidden_states=step_embeds,
                    down_block_additional_residuals=down_res,
                    mid_block_additional_residual=mid_res,
                ).sample
                if do_cfg:
                    noise_uncond, noise_text = noise_pred.chunk(2)
                    noise_pred = noise_uncond + self.guidance_scale_cfg * (noise_text - noise_uncond)

            if len(graph) > 0 and (step_num % every == 0):
                z_var = latents.detach().float().requires_grad_(True)
                ab_t = self.pipe.scheduler.alphas_cumprod[t].to(device=self.device, dtype=torch.float32)
                pred_type = getattr(self.pipe.scheduler.config, "prediction_type", "epsilon")
                z0_hat = predict_x0_from_model_output(
                    latents=z_var,
                    model_output=noise_pred.detach().float(),
                    alpha_bar_t=ab_t,
                    prediction_type=pred_type,
                )
                img_hat = self._latents_to_image(z0_hat.to(self.dtype), (h, w)).float()
                loss = hinge_protocol_loss_torch(
                    image_tensor=img_hat,
                    masks=masks,
                    graph=graph,
                    excluded_regions=excluded_regions,
                )
                loss_val = float(loss.detach().item())
                loss_traj.append(loss_val)
                guidance_steps.append(step_num)
                if loss_val > 1e-6:
                    grad_z = torch.autograd.grad(loss, z_var)[0]
                    if mask_lat is not None:
                        grad_z = grad_z * mask_lat.float()
                    grad_norm = grad_z.norm().clamp(min=1e-6)
                    latents = (latents.float() - self.config.grad_guidance_scale * (grad_z / grad_norm)).to(self.dtype)

            step_out = self.pipe.scheduler.step(noise_pred, t, latents)
            latents = step_out.prev_sample

            if mask_lat is not None and step_idx + 1 < len(active_timesteps):
                t_next = active_timesteps[step_idx + 1]
                known_noise = torch.randn(z_known.shape, generator=gen, dtype=z_known.dtype).to(self.device)
                z_known_noisy = self.pipe.scheduler.add_noise(z_known, known_noise, t_next)
                latents = mask_lat * latents + (1.0 - mask_lat) * z_known_noisy

        with torch.no_grad():
            out_img = self._latents_to_image(latents, (h, w)).float().cpu().numpy().astype(np.float32)
        if target_mask is not None:
            m_bin = (np.asarray(target_mask) > 0.5).astype(np.float32)
            out_img = (m_bin * out_img + (1.0 - m_bin) * np.asarray(init_image, dtype=np.float32)).astype(np.float32)

        backend = "stable_diffusion_v2_1_concat" if self.use_source_concat else (
            "stable_diffusion_v2_1_controlnet" if self.controlnet is not None else "stable_diffusion_v2_1"
        )
        return DiffusionOutput(
            image=out_img,
            guidance_steps_applied=guidance_steps,
            loss_trajectory=loss_traj,
            context_embedding_shape=tuple(cond_embeds.shape),
            backend=backend,
            sigma_used=sigma,
        )

    def synthesize(
        self,
        source_image: np.ndarray,
        source_mod: str,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        base_prompt: str,
        conditioner: ProtocolConditioner,
        excluded_regions: Optional[Iterable[str]] = None,
    ) -> DiffusionOutput:
        return self._run_latent_loop(
            init_image=source_image,
            source_image=source_image,
            prompt=base_prompt,
            masks=masks,
            graph=graph,
            num_steps=self.config.initial_denoise_steps,
            sigma=1.0 if (self.use_source_concat or self.controlnet is not None) else 0.65,
            target_mask=None,
            excluded_regions=excluded_regions,
            round_seed_offset=0,
        )

    def inpaint(
        self,
        current_image: np.ndarray,
        target_mask: np.ndarray,
        source_image: np.ndarray,
        target_mod: str,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        evolved_prompt: str,
        conditioner: ProtocolConditioner,
        round_idx: int,
        excluded_regions: Optional[Iterable[str]] = None,
    ) -> DiffusionOutput:
        sigma_k = self.config.adaptive_sigma(round_idx)
        return self._run_latent_loop(
            init_image=current_image,
            source_image=source_image,
            prompt=evolved_prompt,
            masks=masks,
            graph=graph,
            num_steps=self.config.repaint_steps,
            sigma=sigma_k,
            target_mask=target_mask,
            excluded_regions=excluded_regions,
            round_seed_offset=round_idx,
        )
