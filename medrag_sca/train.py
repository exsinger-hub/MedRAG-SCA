from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import Config, MODALITY_TO_INDEX, normalize_modality
from .diffusion import (
    ConditionalDiffusionSynthesizer,
    ConditionalDiffusionUNet,
    expand_unet_conv_in_for_source_concat,
)
from .eval import discover_brats_cases
from .io import extract_slices, load_slice, load_volume, select_brain_slice_indices
from .protocol import ProtocolConditioner, ProtocolGraph

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    torch = None
    F = None
    DataLoader = None
    Dataset = object


SYNTHETIC_MODALITY_CONTRASTS: Dict[str, Dict[str, float]] = {
    "t1n": {"CSF": 0.22, "GM": 0.56, "WM": 0.74, "Core": 0.34, "Edema": 0.44},
    "t1c": {"CSF": 0.22, "GM": 0.56, "WM": 0.74, "Core": 0.90, "Edema": 0.45},
    "t2w": {"CSF": 0.88, "GM": 0.34, "WM": 0.23, "Core": 0.66, "Edema": 0.79},
    "t2f": {"CSF": 0.12, "GM": 0.55, "WM": 0.44, "Core": 0.68, "Edema": 0.85},
}


def generate_paired_brain_phantom(
    size: int = 64,
    source_mod: str = "t1n",
    target_mod: str = "t2w",
    seed: int = 42,
    contrast_jitter: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    src_m = normalize_modality(source_mod)
    tgt_m = normalize_modality(target_mod)

    yy, xx = np.mgrid[0:size, 0:size]
    cy = size * (0.5 + float(rng.uniform(-0.03, 0.03)))
    cx = size * (0.5 + float(rng.uniform(-0.03, 0.03)))
    ry = size * float(rng.uniform(0.39, 0.44))
    rx = size * float(rng.uniform(0.33, 0.38))

    ny = (yy - cy) / ry
    nx = (xx - cx) / rx
    brain = (nx * nx + ny * ny) <= 1.0
    wm_scale = float(rng.uniform(0.68, 0.76))
    wm_region = ((nx * nx) / wm_scale + (ny * ny) / wm_scale) <= 1.0
    gm_region = brain & (~wm_region)

    vent_dx = size * float(rng.uniform(0.065, 0.085))
    vent_ry = size * float(rng.uniform(0.12, 0.16))
    vent_rx = size * float(rng.uniform(0.038, 0.052))
    left_v = (((yy - cy) / vent_ry) ** 2 + ((xx - (cx - vent_dx)) / vent_rx) ** 2) <= 1.0
    right_v = (((yy - cy) / vent_ry) ** 2 + ((xx - (cx + vent_dx)) / vent_rx) ** 2) <= 1.0
    csf_region = (left_v | right_v) & brain

    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    rad = size * float(rng.uniform(0.14, 0.22))
    ty = cy + rad * np.sin(angle)
    tx = cx + rad * np.cos(angle)
    tumor_r = size * float(rng.uniform(0.065, 0.095))
    dist_t = np.sqrt(((yy - ty) / tumor_r) ** 2 + ((xx - tx) / tumor_r) ** 2)
    core_region = (dist_t <= 0.55) & brain
    edema_region = (dist_t > 0.55) & (dist_t <= 1.0) & brain

    csf = csf_region & (~core_region) & (~edema_region)
    wm = wm_region & (~csf) & (~core_region) & (~edema_region)
    gm = gm_region & (~csf) & (~core_region) & (~edema_region)

    texture = rng.normal(0.0, 0.012, size=(size, size)).astype(np.float32)
    bias_x = np.linspace(-0.02, 0.02, size, dtype=np.float32)[None, :]
    bias_y = np.linspace(-0.02, 0.02, size, dtype=np.float32)[:, None]
    smooth_field = (bias_x * float(rng.uniform(-1.0, 1.0)) + bias_y * float(rng.uniform(-1.0, 1.0))).astype(np.float32)

    def _render(mod: str) -> np.ndarray:
        img = np.zeros((size, size), dtype=np.float32)
        base_levels = SYNTHETIC_MODALITY_CONTRASTS[mod]
        for name, mask in (("GM", gm), ("WM", wm), ("CSF", csf), ("Edema", edema_region), ("Core", core_region)):
            jitter = float(rng.uniform(-contrast_jitter, contrast_jitter)) if contrast_jitter > 0.0 else 0.0
            noise = rng.normal(0.0, 0.008, size=(size, size)).astype(np.float32)
            img[mask] = np.clip(base_levels[name] + jitter + texture[mask] + smooth_field[mask] + noise[mask], 0.02, 0.98)
        return img

    src_img = _render(src_m)
    tgt_img = _render(tgt_m)
    masks = {
        "CSF": csf.astype(np.float32),
        "WM": wm.astype(np.float32),
        "GM": gm.astype(np.float32),
        "Core": core_region.astype(np.float32),
        "Edema": edema_region.astype(np.float32),
    }
    brats_seg = np.zeros((size, size), dtype=np.int32)
    brats_seg[edema_region] = 2
    brats_seg[core_region] = 4
    return src_img, tgt_img, masks, brats_seg


class PairedMRISliceDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[Tuple[np.ndarray, np.ndarray, str]],
        context_vectors: Optional[Sequence[np.ndarray]] = None,
        context_dim: int = 768,
    ) -> None:
        if torch is None:
            raise ImportError("PairedMRISliceDataset requires PyTorch.")
        self.pairs = list(pairs)
        self.context_vectors = list(context_vectors) if context_vectors is not None else None
        self.context_dim = int(context_dim)

    @classmethod
    def from_directories(
        cls,
        source_dir: Union[str, Path],
        target_dir: Union[str, Path],
        target_mod: str,
        image_size: Optional[int] = None,
        context_dim: int = 768,
    ) -> "PairedMRISliceDataset":
        src_root = Path(source_dir)
        tgt_root = Path(target_dir)
        mod = normalize_modality(target_mod)
        pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
        for src_path in sorted(src_root.iterdir()):
            if src_path.suffix.lower() not in (".npy", ".png", ".jpg", ".jpeg", ".gz", ".nii"):
                continue
            tgt_path = tgt_root / src_path.name
            if not tgt_path.exists():
                continue
            s_img = load_slice(src_path, normalize=True)
            t_img = load_slice(tgt_path, normalize=True)
            if image_size is not None and s_img.shape != (image_size, image_size):
                s_t = torch.from_numpy(s_img).unsqueeze(0).unsqueeze(0)
                t_t = torch.from_numpy(t_img).unsqueeze(0).unsqueeze(0)
                s_img = F.interpolate(s_t, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze().numpy()
                t_img = F.interpolate(t_t, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze().numpy()
            pairs.append((s_img.astype(np.float32), t_img.astype(np.float32), mod))
        if not pairs:
            raise ValueError(f"No matching MRI slices found in {src_root} and {tgt_root}.")
        return cls(pairs=pairs, context_dim=context_dim)

    @classmethod
    def from_brats_root(
        cls,
        dataset_root: Union[str, Path],
        source_mod: str,
        target_mod: str,
        split_ids: Optional[Sequence[str]] = None,
        num_slices: int = 16,
        image_size: Optional[int] = None,
        context_dim: int = 768,
        slice_axis: int = 2,
    ) -> "PairedMRISliceDataset":
        mod = normalize_modality(target_mod)
        cases = discover_brats_cases(
            dataset_root=dataset_root,
            source_mod=source_mod,
            target_mod=target_mod,
            split_ids=split_ids,
        )
        pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
        for spec in cases:
            if spec.target_path is None:
                continue
            src_vol = load_volume(spec.source_path)
            tgt_vol = load_volume(spec.target_path)
            seg_vol = load_volume(spec.seg_path) if spec.seg_path is not None else None
            indices = (
                [0]
                if src_vol.ndim == 2
                else select_brain_slice_indices(
                    volume=src_vol,
                    num_slices=num_slices,
                    axis=slice_axis,
                    seg_volume=seg_vol,
                )
            )
            src_slices = extract_slices(src_vol, indices, axis=slice_axis, normalize=True)
            tgt_slices = extract_slices(tgt_vol, indices, axis=slice_axis, normalize=True)
            for s_img, t_img in zip(src_slices, tgt_slices):
                if image_size is not None and s_img.shape != (image_size, image_size):
                    s_t = torch.from_numpy(s_img).unsqueeze(0).unsqueeze(0)
                    t_t = torch.from_numpy(t_img).unsqueeze(0).unsqueeze(0)
                    s_img = F.interpolate(s_t, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze().numpy()
                    t_img = F.interpolate(t_t, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze().numpy()
                pairs.append((s_img.astype(np.float32), t_img.astype(np.float32), mod))
        if not pairs:
            raise ValueError(f"No paired MRI slices found under {dataset_root}.")
        return cls(pairs=pairs, context_dim=context_dim)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, "torch.Tensor"]:
        src, tgt, mod = self.pairs[idx]
        src_t = torch.from_numpy(np.clip(src, 0.0, 1.0).astype(np.float32) * 2.0 - 1.0).unsqueeze(0)
        tgt_t = torch.from_numpy(np.clip(tgt, 0.0, 1.0).astype(np.float32) * 2.0 - 1.0).unsqueeze(0)
        mod_idx = torch.tensor(MODALITY_TO_INDEX[normalize_modality(mod)], dtype=torch.long)
        if self.context_vectors is not None:
            ctx = torch.from_numpy(np.asarray(self.context_vectors[idx], dtype=np.float32))
        else:
            ctx = torch.zeros(self.context_dim, dtype=torch.float32)
        return {
            "source": src_t,
            "target": tgt_t,
            "target_mod_idx": mod_idx,
            "context": ctx,
        }


@dataclass
class TrainingReport:
    epoch_losses: List[float] = field(default_factory=list)
    initial_loss: float = 0.0
    final_loss: float = 0.0
    num_parameters: int = 0
    checkpoint_path: Optional[str] = None


def train_conditional_diffusion(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray, str]],
    config: Optional[Config] = None,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    context_vectors: Optional[Sequence[np.ndarray]] = None,
    save_path: Optional[Union[str, Path]] = None,
    synthesizer: Optional[ConditionalDiffusionSynthesizer] = None,
    source_mod: Optional[str] = None,
    pathology: str = "glioma",
    cond_drop_prob: float = 0.0,
) -> Tuple[ConditionalDiffusionSynthesizer, TrainingReport]:
    if torch is None or F is None or DataLoader is None:
        raise ImportError("train_conditional_diffusion requires PyTorch.")

    cfg = config or Config()
    synth = synthesizer or ConditionalDiffusionSynthesizer(config=cfg)
    model = synth.model
    device = synth.device
    alphas_cumprod = synth.alphas_cumprod
    num_t = synth.num_timesteps

    resolved_contexts = context_vectors
    if resolved_contexts is None and source_mod is not None and len(pairs) > 0:
        conditioner = ProtocolConditioner(
            lambda_cond=cfg.lambda_cond,
            embedding_dim=model.context_dim,
            device="cpu",
        )
        src_norm = normalize_modality(source_mod)
        cache: Dict[str, np.ndarray] = {}
        auto_ctx: List[np.ndarray] = []
        for _src, _tgt, mod in pairs:
            m = normalize_modality(mod)
            if m not in cache:
                prompt = conditioner.build_base_prompt(src_norm, m, pathology)
                cache[m] = np.asarray(
                    conditioner.compute_context(prompt, ProtocolGraph(modality=m), as_torch=False),
                    dtype=np.float32,
                )
            auto_ctx.append(cache[m])
        resolved_contexts = auto_ctx

    dataset = PairedMRISliceDataset(
        pairs=pairs,
        context_vectors=resolved_contexts,
        context_dim=model.context_dim,
    )
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    step_gen = torch.Generator(device="cpu")
    step_gen.manual_seed(cfg.seed + 17)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    model.train()

    epoch_losses: List[float] = []
    for _epoch in range(int(epochs)):
        running = 0.0
        n_batches = 0
        for batch in loader:
            x_src = batch["source"].to(device)
            x_0 = batch["target"].to(device)
            mod_idx = batch["target_mod_idx"].to(device)
            ctx = batch["context"].to(device)

            b = x_0.shape[0]
            if cond_drop_prob > 0.0:
                drop_mask = (torch.rand(b, generator=step_gen).to(device) < float(cond_drop_prob)).float().view(b, 1)
                ctx = ctx * (1.0 - drop_mask)
            t = torch.randint(0, num_t, (b,), generator=step_gen, dtype=torch.long).to(device)
            noise = torch.randn(x_0.shape, generator=step_gen, dtype=x_0.dtype).to(device)
            ab_t = alphas_cumprod[t].view(b, 1, 1, 1)
            x_t = torch.sqrt(ab_t) * x_0 + torch.sqrt(1.0 - ab_t) * noise

            pred_noise = model(x_t, x_src, t, mod_idx, ctx)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running += float(loss.detach().item())
            n_batches += 1

        epoch_losses.append(running / max(1, n_batches))

    model.eval()
    ckpt_str = None
    if save_path is not None:
        ckpt_str = str(synth.save_checkpoint(save_path))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report = TrainingReport(
        epoch_losses=epoch_losses,
        initial_loss=epoch_losses[0] if epoch_losses else 0.0,
        final_loss=epoch_losses[-1] if epoch_losses else 0.0,
        num_parameters=n_params,
        checkpoint_path=ckpt_str,
    )
    return synth, report


def train_sd21_brats(
    source_dir: Optional[Union[str, Path]] = None,
    target_dir: Optional[Union[str, Path]] = None,
    source_mod: str = "t1n",
    target_mod: str = "t2w",
    output_dir: Union[str, Path] = "checkpoints/sd21_brats",
    config: Optional[Config] = None,
    epochs: int = 5,
    batch_size: int = 2,
    lr: float = 1e-5,
    mode: str = "concat",
    pathology: str = "glioma",
    cond_drop_prob: float = 0.1,
    dataset_root: Optional[Union[str, Path]] = None,
    split_ids: Optional[Sequence[str]] = None,
    num_slices: int = 16,
) -> TrainingReport:
    if torch is None or F is None or DataLoader is None:
        raise ImportError("train_sd21_brats requires PyTorch and diffusers.")
    try:
        from diffusers import DDPMScheduler, StableDiffusionPipeline
    except ImportError as exc:
        raise ImportError("train_sd21_brats requires diffusers.") from exc

    cfg = config or Config()
    device = torch.device(cfg.device)
    if dataset_root is not None:
        dataset = PairedMRISliceDataset.from_brats_root(
            dataset_root=dataset_root,
            source_mod=source_mod,
            target_mod=target_mod,
            split_ids=split_ids,
            num_slices=num_slices,
            image_size=512,
            context_dim=cfg.diffusion_context_dim,
        )
    elif source_dir is not None and target_dir is not None:
        dataset = PairedMRISliceDataset.from_directories(
            source_dir=source_dir,
            target_dir=target_dir,
            target_mod=target_mod,
            image_size=512,
            context_dim=cfg.diffusion_context_dim,
        )
    else:
        raise ValueError("Provide either dataset_root or both source_dir and target_dir.")
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)

    pipe = StableDiffusionPipeline.from_pretrained(cfg.sd_model_id, torch_dtype=torch.float32)
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    vae = pipe.vae.to(device).eval()
    text_encoder = pipe.text_encoder.to(device).eval()
    unet = pipe.unet.to(device)
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in text_encoder.parameters():
        p.requires_grad_(False)

    if mode == "concat":
        expand_unet_conv_in_for_source_concat(unet, extra_channels=4)
        trainable_params = list(unet.parameters())
    elif mode == "lora":
        try:
            from peft import LoraConfig
        except ImportError as exc:
            raise ImportError("LoRA fine-tuning requires 'peft'. Install with: pip install peft") from exc
        expand_unet_conv_in_for_source_concat(unet, extra_channels=4)
        unet.requires_grad_(False)
        unet.conv_in.requires_grad_(True)
        lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
        unet.add_adapter(lora_cfg)
        trainable_params = [p for p in unet.parameters() if p.requires_grad]
    else:
        raise ValueError(f"Unsupported SD fine-tuning mode '{mode}'. Use 'concat' or 'lora'.")

    prompt = ProtocolConditioner.build_base_prompt(source_mod, target_mod, pathology)
    tokens = pipe.tokenizer(
        [prompt, ""],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        prompt_embeds_pair = text_encoder(tokens.input_ids.to(device))[0]
        base_prompt_embed = prompt_embeds_pair[0:1]
        empty_prompt_embed = prompt_embeds_pair[1:2]

    pred_type = str(getattr(noise_scheduler.config, "prediction_type", "epsilon")).lower()
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=1e-2)
    unet.train()
    epoch_losses: List[float] = []

    for _epoch in range(int(epochs)):
        running = 0.0
        n_batches = 0
        for batch in loader:
            src_rgb = batch["source"].repeat(1, 3, 1, 1).to(device)
            tgt_rgb = batch["target"].repeat(1, 3, 1, 1).to(device)
            b = src_rgb.shape[0]
            with torch.no_grad():
                z_src = vae.encode(src_rgb).latent_dist.mean * vae.config.scaling_factor
                z_0 = vae.encode(tgt_rgb).latent_dist.sample() * vae.config.scaling_factor

            noise = torch.randn_like(z_0)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (b,), device=device).long()
            z_t = noise_scheduler.add_noise(z_0, noise, timesteps)

            enc_states = base_prompt_embed.expand(b, -1, -1).clone()
            z_src_cond = z_src
            if cond_drop_prob > 0.0:
                drop_flags = torch.rand(b, device=device) < float(cond_drop_prob)
                if bool(drop_flags.any()):
                    z_src_cond = z_src.clone()
                    z_src_cond[drop_flags] = 0.0
                    enc_states[drop_flags] = empty_prompt_embed.expand(int(drop_flags.sum().item()), -1, -1)

            model_in = torch.cat([z_t, z_src_cond], dim=1)
            pred = unet(model_in, timesteps, encoder_hidden_states=enc_states).sample
            if pred_type == "v_prediction":
                target = noise_scheduler.get_velocity(z_0, noise, timesteps)
            elif pred_type == "sample":
                target = z_0
            else:
                target = noise

            loss = F.mse_loss(pred, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            running += float(loss.detach().item())
            n_batches += 1
        epoch_losses.append(running / max(1, n_batches))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if mode == "lora":
        pipe.save_lora_weights(str(out_path))
        torch.save(unet.conv_in.state_dict(), str(out_path / "conv_in.pt"))
    else:
        unet.save_pretrained(str(out_path))

    return TrainingReport(
        epoch_losses=epoch_losses,
        initial_loss=epoch_losses[0] if epoch_losses else 0.0,
        final_loss=epoch_losses[-1] if epoch_losses else 0.0,
        num_parameters=sum(p.numel() for p in trainable_params),
        checkpoint_path=str(out_path),
    )
