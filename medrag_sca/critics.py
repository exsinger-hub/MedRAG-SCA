from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config, MODALITY_ORDER, NORMAL_TISSUES, normalize_modality
from .protocol import ConstraintLookupTable, ProtocolConstraint, ProtocolGraph

try:
    from scipy.ndimage import binary_dilation
except ImportError:
    binary_dilation = None

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    import torchvision.models as tv_models
except ImportError:
    tv_models = None

try:
    import open_clip
except ImportError:
    open_clip = None

try:
    from PIL import Image
except ImportError:
    Image = None


MODALITY_CANONICAL_PROMPTS: Dict[str, str] = {
    "t1n": (
        "Clinical native T1-weighted brain MRI: white matter hyperintense relative to gray matter, "
        "hypointense dark cerebrospinal fluid."
    ),
    "t1c": (
        "Clinical post-contrast T1-weighted brain MRI with gadolinium enhancement: "
        "bright enhancing tumor core, white matter brighter than gray matter, dark CSF."
    ),
    "t2w": (
        "Clinical T2-weighted brain MRI: markedly hyperintense bright cerebrospinal fluid, "
        "gray matter mildly hyperintense relative to white matter."
    ),
    "t2f": (
        "Clinical T2-FLAIR brain MRI: fluid-suppressed dark cerebrospinal fluid, "
        "gray matter mildly hyperintense relative to white matter, bright peritumoral edema."
    ),
}


def dilate_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if kernel_size <= 1 or not binary.any():
        return binary.copy()
    if binary_dilation is not None:
        structure = np.ones((kernel_size, kernel_size), dtype=bool)
        return binary_dilation(binary, structure=structure)

    pad = kernel_size // 2
    padded = np.pad(binary, pad_width=pad, mode="constant", constant_values=False)
    h, w = binary.shape
    out = np.zeros_like(binary, dtype=bool)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def soft_dice(mask_a: np.ndarray, mask_b: np.ndarray, eps: float = 1e-6) -> float:
    a = np.asarray(mask_a, dtype=np.float32)
    b = np.asarray(mask_b, dtype=np.float32)
    denom = float(a.sum() + b.sum())
    if denom < eps:
        return 1.0
    inter = float((a * b).sum())
    return float((2.0 * inter + eps) / (denom + eps))


@dataclass
class AnatomistReport:
    score: float
    error_mask: np.ndarray
    violated_constraints: List[ProtocolConstraint]
    ratios: Dict[Tuple[str, str], float]
    evaluated_constraints: List[ProtocolConstraint]


class AnatomistCritic:
    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config()

    def evaluate(
        self,
        image: np.ndarray,
        masks: Dict[str, np.ndarray],
        graph: ProtocolGraph,
        excluded_regions: Optional[Iterable[str]] = None,
        eps: float = 1e-6,
    ) -> AnatomistReport:
        img = np.asarray(image, dtype=np.float32)
        error_mask = np.zeros(img.shape, dtype=bool)
        violated: List[ProtocolConstraint] = []
        evaluated: List[ProtocolConstraint] = []
        ratios: Dict[Tuple[str, str], float] = {}

        total_weight = 0.0
        violated_weight = 0.0

        for c in graph.normal_tissue_constraints(excluded_regions=excluded_regions):
            ma = masks.get(c.tissue_a)
            mb = masks.get(c.tissue_b)
            if ma is None or mb is None:
                continue
            ma_bool = np.asarray(ma) > 0.5
            mb_bool = np.asarray(mb) > 0.5
            if not ma_bool.any() or not mb_bool.any():
                continue

            evaluated.append(c)
            mu_a = float(img[ma_bool].mean())
            mu_b = float(img[mb_bool].mean())
            r_ab = mu_a / (mu_b + eps)
            ratios[(c.tissue_a, c.tissue_b)] = r_ab

            w_c = float(self.config.evidence_weights.get(c.level, 0.4))
            total_weight += w_c
            if r_ab < c.tau_lo or r_ab > c.tau_hi:
                violated.append(c)
                violated_weight += w_c
                pair_union = ma_bool | mb_bool
                error_mask |= dilate_mask(pair_union, kernel_size=self.config.dilation_kernel)

        has_normal_constraints = len(graph.normal_tissue_constraints()) > 0
        if total_weight <= 0.0:
            score = 0.0 if has_normal_constraints else 1.0
        else:
            score = float(1.0 - (violated_weight / total_weight))
        return AnatomistReport(
            score=score,
            error_mask=error_mask,
            violated_constraints=violated,
            ratios=ratios,
            evaluated_constraints=evaluated,
        )


@dataclass
class FailsafeState:
    fused_masks: Dict[str, np.ndarray]
    region_dice: Dict[str, float]
    mismatch_flags: Dict[str, int]
    unstable_regions: List[str]
    unstable_streaks: Dict[str, int]
    rag_suspended: bool
    reduced_confidence: bool
    used_atlas_scaffold: bool = False


class GeometricFailsafe:
    def __init__(
        self,
        source_masks: Dict[str, np.ndarray],
        config: Optional[Config] = None,
        atlas_prior: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.config = config or Config()
        self.beta = float(self.config.failsafe_beta)
        self.dice_threshold = float(self.config.failsafe_dice)
        self.patience = int(self.config.failsafe_patience)
        self.atlas_prior = (
            {k: np.asarray(v, dtype=np.float32).copy() for k, v in atlas_prior.items()}
            if atlas_prior is not None
            else None
        )
        self.fused_masks: Dict[str, np.ndarray] = {
            r: np.asarray(source_masks[r], dtype=np.float32).copy()
            for r in source_masks
        }
        self.unstable_streaks: Dict[str, int] = {r: 0 for r in self.fused_masks}
        self.rag_suspended: bool = False
        self.reduced_confidence: bool = False

    def update(self, predicted_masks: Dict[str, np.ndarray]) -> FailsafeState:
        region_dice: Dict[str, float] = {}
        mismatch_flags: Dict[str, int] = {}
        unstable_regions: List[str] = []

        for region, prev_mask in list(self.fused_masks.items()):
            pred = predicted_masks.get(region)
            if pred is None:
                region_dice[region] = 1.0
                mismatch_flags[region] = 0
                continue
            pred_f = np.asarray(pred, dtype=np.float32)
            if float(prev_mask.sum()) < 1.0 and float(pred_f.sum()) < 1.0:
                region_dice[region] = 1.0
                mismatch_flags[region] = 0
                self.unstable_streaks[region] = 0
                continue

            next_mask = self.beta * prev_mask + (1.0 - self.beta) * pred_f
            d_val = soft_dice(next_mask, prev_mask)
            delta = 1 if d_val < self.dice_threshold else 0

            self.fused_masks[region] = next_mask
            region_dice[region] = d_val
            mismatch_flags[region] = delta

            if delta == 1:
                unstable_regions.append(region)
                self.unstable_streaks[region] = self.unstable_streaks.get(region, 0) + 1
            else:
                self.unstable_streaks[region] = 0

        used_atlas = False
        if any(streak >= self.patience for streak in self.unstable_streaks.values()):
            self.rag_suspended = True
            self.reduced_confidence = True
            if self.atlas_prior is not None:
                used_atlas = True
                for r, atlas_mask in self.atlas_prior.items():
                    if r in self.fused_masks and atlas_mask.shape == self.fused_masks[r].shape:
                        self.fused_masks[r] = atlas_mask.copy()

        return FailsafeState(
            fused_masks={k: v.copy() for k, v in self.fused_masks.items()},
            region_dice=region_dice,
            mismatch_flags=mismatch_flags,
            unstable_regions=unstable_regions,
            unstable_streaks=dict(self.unstable_streaks),
            rag_suspended=self.rag_suspended,
            reduced_confidence=self.reduced_confidence,
            used_atlas_scaffold=used_atlas,
        )


class CalibratedModalityScorer:
    _RATIO_PAIRS: Tuple[Tuple[str, str], ...] = (
        ("CSF", "WM"),
        ("GM", "WM"),
        ("CSF", "GM"),
    )

    def __init__(
        self,
        lookup_table: Optional[ConstraintLookupTable] = None,
        null_mahalanobis_sq: float = 9.0,
    ) -> None:
        self.null_mahalanobis_sq = float(null_mahalanobis_sq)
        self._means: Dict[str, np.ndarray] = {}
        self._stds: Dict[str, np.ndarray] = {}
        table = lookup_table or ConstraintLookupTable.from_yaml()
        self._init_from_lookup_table(table)

    def _init_from_lookup_table(self, table: ConstraintLookupTable) -> None:
        for mod in MODALITY_ORDER:
            means: List[float] = []
            stds: List[float] = []
            for ta, tb in self._RATIO_PAIRS:
                entries = [
                    e
                    for e in table.entries
                    if e.modality == mod
                    and not e.edge_case
                    and e.tissue_a == ta
                    and e.tissue_b == tb
                ]
                if entries:
                    log_los = [np.log(max(e.tau_lo, 1e-3)) for e in entries]
                    log_his = [np.log(max(e.tau_hi, 1e-3)) for e in entries]
                    m_val = float(0.5 * (np.median(log_los) + np.median(log_his)))
                    half_w = float(0.5 * (np.median(log_his) - np.median(log_los)))
                    s_val = max(half_w, 0.16)
                else:
                    m_val = 0.0
                    s_val = 0.35
                means.append(m_val)
                stds.append(s_val)
            self._means[mod] = np.asarray(means, dtype=np.float32)
            self._stds[mod] = np.asarray(stds, dtype=np.float32)

    @staticmethod
    def extract_log_ratios(
        image: np.ndarray,
        target_mod: str,
        masks: Optional[Dict[str, np.ndarray]] = None,
        eps: float = 1e-4,
    ) -> Optional[np.ndarray]:
        img = np.asarray(image, dtype=np.float32)
        if masks is not None and all(
            k in masks and (np.asarray(masks[k]) > 0.5).any() for k in NORMAL_TISSUES
        ):
            mu_csf = float(img[np.asarray(masks["CSF"]) > 0.5].mean())
            mu_gm = float(img[np.asarray(masks["GM"]) > 0.5].mean())
            mu_wm = float(img[np.asarray(masks["WM"]) > 0.5].mean())
        else:
            fg = img[img > 0.05]
            if fg.size < 10:
                return None
            q20, q50, q85 = np.percentile(fg, [20, 50, 85])
            if target_mod == "t2w":
                mu_wm, mu_gm, mu_csf = float(q20), float(q50), float(q85)
            elif target_mod == "t2f":
                mu_csf, mu_wm, mu_gm = float(q20), float(q50), float(q85)
            else:
                mu_csf, mu_gm, mu_wm = float(q20), float(q50), float(q85)

        r_csf_wm = np.log(max(mu_csf, eps) / max(mu_wm, eps))
        r_gm_wm = np.log(max(mu_gm, eps) / max(mu_wm, eps))
        r_csf_gm = np.log(max(mu_csf, eps) / max(mu_gm, eps))
        return np.asarray([r_csf_wm, r_gm_wm, r_csf_gm], dtype=np.float32)

    def fit(
        self,
        images: Sequence[np.ndarray],
        masks_list: Sequence[Optional[Dict[str, np.ndarray]]],
        modalities: Sequence[str],
    ) -> None:
        buckets: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITY_ORDER}
        for img, masks, mod in zip(images, masks_list, modalities):
            m_norm = normalize_modality(mod)
            feat = self.extract_log_ratios(img, target_mod=m_norm, masks=masks)
            if feat is not None:
                buckets[m_norm].append(feat)
        for mod, vecs in buckets.items():
            if len(vecs) >= 2:
                arr = np.stack(vecs, axis=0)
                self._means[mod] = arr.mean(axis=0).astype(np.float32)
                self._stds[mod] = np.maximum(arr.std(axis=0), 0.12).astype(np.float32)

    def score(
        self,
        image: np.ndarray,
        target_mod: str,
        masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> float:
        mod = normalize_modality(target_mod)
        feat = self.extract_log_ratios(image, target_mod=mod, masks=masks)
        if feat is None:
            return 0.0

        competing_mods = [m for m in ("t1n", "t2w", "t2f") if m != mod]
        if mod == "t1c":
            competing_mods = ["t2w", "t2f"]
        candidates = [mod] + competing_mods

        log_likes: List[float] = []
        for cand in candidates:
            diff = (feat - self._means[cand]) / self._stds[cand]
            dist_sq = float(np.sum(diff * diff))
            log_likes.append(-0.5 * dist_sq)

        log_likes.append(-0.5 * self.null_mahalanobis_sq)
        logits = np.asarray(log_likes, dtype=np.float64)
        logits = logits - float(np.max(logits))
        probs = np.exp(logits) / float(np.sum(np.exp(logits)))
        return float(probs[0])


class RadiologistCritic:
    def __init__(
        self,
        config: Optional[Config] = None,
        use_pretrained: Optional[bool] = None,
        custom_scorer: Optional[Callable[[np.ndarray, str], float]] = None,
        clip_model=None,
        clip_preprocess=None,
        clip_tokenizer=None,
        lookup_table: Optional[ConstraintLookupTable] = None,
    ) -> None:
        self.config = config or Config()
        self._custom_scorer = custom_scorer
        self._model = clip_model
        self._preprocess = clip_preprocess
        self._tokenizer = clip_tokenizer
        self._calibrated_scorer = CalibratedModalityScorer(
            lookup_table=lookup_table or ConstraintLookupTable.from_yaml(self.config.lookup_table_path)
        )

        if custom_scorer is not None:
            self.backend = "custom"
        elif clip_model is not None and clip_tokenizer is not None:
            self.backend = "biomedclip"
        else:
            self.backend = "calibrated_ratio_scorer"

        should_load = (
            self.config.use_pretrained_encoders if use_pretrained is None else bool(use_pretrained)
        )
        if (
            custom_scorer is None
            and self._model is None
            and should_load
            and open_clip is not None
            and torch is not None
        ):
            try:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.config.biomedclip_model
                )
                model = model.to(self.config.device)
                model.eval()
                self._model = model
                self._preprocess = preprocess
                self._tokenizer = open_clip.get_tokenizer(self.config.biomedclip_model)
                self.backend = "biomedclip"
            except Exception:
                self._model = None
                self._preprocess = None
                self._tokenizer = None
                self.backend = "calibrated_ratio_scorer"

    def fit_reference_distributions(
        self,
        images: Sequence[np.ndarray],
        masks_list: Sequence[Optional[Dict[str, np.ndarray]]],
        modalities: Sequence[str],
    ) -> None:
        self._calibrated_scorer.fit(images=images, masks_list=masks_list, modalities=modalities)

    def _score_biomedclip(
        self,
        image: np.ndarray,
        enhanced_prompt: str,
        target_mod: str,
    ) -> float:
        assert torch is not None
        arr = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        if self._preprocess is not None and Image is not None:
            rgb = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="L").convert("RGB")
            img_tensor = self._preprocess(rgb).unsqueeze(0).to(self.config.device)
        else:
            img_tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.config.device)

        mode = str(self.config.radiologist_biomedclip_mode).lower()
        if mode == "contrastive_softmax":
            prompts: List[str] = []
            target_idx = 0
            for idx, mod in enumerate(MODALITY_ORDER):
                if mod == target_mod:
                    target_idx = idx
                    prompts.append(enhanced_prompt)
                else:
                    prompts.append(MODALITY_CANONICAL_PROMPTS[mod])

            txt_tokens = self._tokenizer(prompts)
            if isinstance(txt_tokens, torch.Tensor):
                txt_tokens = txt_tokens.to(self.config.device)

            with torch.no_grad():
                img_feat = self._model.encode_image(img_tensor)
                txt_feat = self._model.encode_text(txt_tokens)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                cosines = (img_feat @ txt_feat.T).squeeze(0)

                logit_scale = getattr(self._model, "logit_scale", None)
                if isinstance(logit_scale, torch.Tensor):
                    scale = float(logit_scale.exp().clamp(min=1.0, max=100.0).item())
                elif logit_scale is not None:
                    scale = float(np.clip(np.exp(float(logit_scale)), 1.0, 100.0))
                else:
                    scale = float(self.config.radiologist_logit_scale)

                probs = torch.softmax(cosines * scale, dim=-1)
                return float(probs[target_idx].item())

        txt_tokens = self._tokenizer([enhanced_prompt])
        if isinstance(txt_tokens, torch.Tensor):
            txt_tokens = txt_tokens.to(self.config.device)

        with torch.no_grad():
            img_feat = self._model.encode_image(img_tensor)
            txt_feat = self._model.encode_text(txt_tokens)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            raw_dot = float((img_feat * txt_feat).sum(dim=-1).item())

        scaled = float(self.config.radiologist_dot_scale) * max(raw_dot, 0.0)
        return float(np.clip(scaled, 0.0, 1.0))

    def score(
        self,
        image: np.ndarray,
        enhanced_prompt: str,
        target_mod: Optional[str] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> float:
        if self._custom_scorer is not None:
            return float(self._custom_scorer(image, enhanced_prompt))

        mod = (
            normalize_modality(target_mod)
            if target_mod is not None
            else self._infer_modality_from_prompt(enhanced_prompt)
        )

        if (
            self.backend == "biomedclip"
            and self._model is not None
            and self._tokenizer is not None
            and torch is not None
        ):
            return self._score_biomedclip(image, enhanced_prompt=enhanced_prompt, target_mod=mod)

        return self._calibrated_scorer.score(image=image, target_mod=mod, masks=masks)

    @staticmethod
    def _infer_modality_from_prompt(prompt: str) -> str:
        low = prompt.lower()
        if "flair" in low or "t2f" in low or "fluid-suppressed" in low:
            return "t2f"
        if "t2-weighted" in low or "t2w" in low:
            return "t2w"
        if "post-contrast" in low or "t1c" in low or "t1ce" in low:
            return "t1c"
        return "t1n"


@dataclass
class DiagnosticianReport:
    shield_mask: np.ndarray
    feature_distance_map: np.ndarray
    overlap_ratio: float
    should_halt: bool


class DiagnosticianCritic:
    def __init__(
        self,
        config: Optional[Config] = None,
        radimagenet_weights: Optional[str] = None,
        allow_imagenet_download: Optional[bool] = None,
        feature_extractor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.config = config or Config()
        self.tau_feat = float(self.config.tau_feature)
        self.overlap_stop = float(self.config.shield_overlap_stop)
        self._custom_extractor = feature_extractor
        self._backbone = None
        self.backend = "custom" if feature_extractor is not None else "structural_gradient"

        weights_path = radimagenet_weights or self.config.radimagenet_weights
        use_imagenet = (
            self.config.use_imagenet_fallback
            if allow_imagenet_download is None
            else bool(allow_imagenet_download)
        )
        if feature_extractor is None and torch is not None and tv_models is not None:
            if weights_path is not None and Path(weights_path).exists():
                self._init_resnet50(weights_path=weights_path, use_imagenet=False)
            elif use_imagenet:
                self._init_resnet50(weights_path=None, use_imagenet=True)

    def _init_resnet50(
        self,
        weights_path: Optional[str],
        use_imagenet: bool,
    ) -> None:
        assert torch is not None and tv_models is not None
        loaded_radimagenet = False
        weights_arg = None

        if weights_path is None:
            if not use_imagenet:
                return
            try:
                weights_arg = tv_models.ResNet50_Weights.DEFAULT
                model = tv_models.resnet50(weights=weights_arg)
            except Exception:
                self._backbone = None
                self.backend = "modality_invariant_structural"
                return
        else:
            model = tv_models.resnet50(weights=None)
            ckpt = torch.load(weights_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            cleaned = {}
            for k, v in state.items():
                key = k
                for prefix in ("module.", "backbone.", "encoder."):
                    if key.startswith(prefix):
                        key = key[len(prefix) :]
                cleaned[key] = v
            model.load_state_dict(cleaned, strict=False)
            loaded_radimagenet = True

        self._backbone = torch.nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        ).to(self.config.device)
        self._backbone.eval()
        self.backend = (
            "radimagenet_resnet50_layer4" if loaded_radimagenet else "imagenet_resnet50_layer4"
        )

    @staticmethod
    def _box_blur_3x3(arr: np.ndarray) -> np.ndarray:
        pad = np.pad(arr, 1, mode="edge")
        return (
            pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
            + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
            + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
        ) / 9.0

    @classmethod
    def _structural_gradient_channels(cls, image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, dtype=np.float32)
        fg = img[img > 0.02]
        scale = float(np.std(fg)) if fg.size > 10 else float(np.std(img))
        mean = float(np.mean(fg)) if fg.size > 10 else float(np.mean(img))
        z = (img - mean) / (scale + 1e-6)

        z_smooth = cls._box_blur_3x3(z)
        z_coarse = cls._box_blur_3x3(z_smooth)
        gy1, gx1 = np.gradient(z_smooth)
        gy2, gx2 = np.gradient(z_coarse)

        g1 = np.sqrt(gx1 * gx1 + gy1 * gy1 + 1e-8)
        g2 = np.sqrt(gx2 * gx2 + gy2 * gy2 + 1e-8)
        g1_ref = float(np.percentile(g1, 95)) + 1e-4
        g2_ref = float(np.percentile(g2, 95)) + 1e-4
        g1_norm = np.clip(g1 / g1_ref, 0.0, 2.0)
        g2_norm = np.clip(g2 / g2_ref, 0.0, 2.0)

        denom = gx2 * gx2 + gy2 * gy2 + 0.12
        orient_cos = (gx2 * gx2 - gy2 * gy2) / denom
        orient_sin = (2.0 * gx2 * gy2) / denom

        baseline = np.ones_like(z, dtype=np.float32) * 3.0
        return np.stack([baseline, g1_norm, g2_norm, orient_cos, orient_sin], axis=0).astype(np.float32)

    @classmethod
    def _same_modality_features(cls, image: np.ndarray) -> np.ndarray:
        img = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        struct = cls._structural_gradient_channels(img)
        intensity_chan = (img * 2.5)[None, :, :]
        feats = np.concatenate([intensity_chan, struct], axis=0).astype(np.float32)
        norms = np.linalg.norm(feats, axis=0, keepdims=True)
        return feats / np.where(norms > 1e-6, norms, 1.0)

    def extract_features(self, image: np.ndarray, same_modality: bool = False) -> np.ndarray:
        if self._custom_extractor is not None:
            feats = np.asarray(self._custom_extractor(image), dtype=np.float32)
            norms = np.linalg.norm(feats, axis=0, keepdims=True)
            return feats / np.where(norms > 1e-6, norms, 1.0)

        img = np.asarray(image, dtype=np.float32)
        h, w = img.shape

        if self._backbone is not None and torch is not None and F is not None:
            if same_modality:
                std = float(img.std())
                norm_img = (img - float(img.mean())) / (std + 1e-6)
                tensor = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
            else:
                chans = self._structural_gradient_channels(img)
                rgb_struct = np.stack([chans[1], 0.5 * (chans[3] + 1.0), 0.5 * (chans[4] + 1.0)], axis=0)
                tensor = torch.from_numpy(rgb_struct).unsqueeze(0)
            tensor = tensor.to(device=self.config.device, dtype=torch.float32)
            with torch.no_grad():
                fmap = self._backbone(tensor)
                fmap = F.interpolate(fmap, size=(h, w), mode="bilinear", align_corners=False)
                fmap = F.normalize(fmap, p=2, dim=1)
            return fmap.squeeze(0).detach().cpu().numpy().astype(np.float32)

        if same_modality:
            return self._same_modality_features(img)

        feats = self._structural_gradient_channels(img)
        norms = np.linalg.norm(feats, axis=0, keepdims=True)
        return feats / np.where(norms > 1e-6, norms, 1.0)

    def feature_distance(
        self,
        reference_image: np.ndarray,
        target_image: np.ndarray,
        same_modality: bool = False,
    ) -> np.ndarray:
        f_ref = self.extract_features(reference_image, same_modality=same_modality)
        f_tgt = self.extract_features(target_image, same_modality=same_modality)
        diff = f_ref - f_tgt
        return np.linalg.norm(diff, axis=0).astype(np.float32)

    def build_shield(
        self,
        source_image: np.ndarray,
        synthesized_image: np.ndarray,
        masks: Dict[str, np.ndarray],
        existing_shield: Optional[np.ndarray] = None,
        reference_image: Optional[np.ndarray] = None,
        same_modality: bool = False,
        ignore_drift_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = source_image.shape
        core = np.asarray(masks.get("Core", np.zeros((h, w), dtype=np.float32))) > 0.5
        edema = np.asarray(masks.get("Edema", np.zeros((h, w), dtype=np.float32))) > 0.5
        seg_shield = dilate_mask(core | edema, kernel_size=self.config.dilation_kernel)

        ref_img = reference_image if reference_image is not None else source_image
        dist_map = self.feature_distance(
            reference_image=ref_img,
            target_image=synthesized_image,
            same_modality=same_modality,
        )
        feat_shield = dist_map > self.tau_feat
        if ignore_drift_mask is not None:
            feat_shield = feat_shield & (~np.asarray(ignore_drift_mask, dtype=bool))
        shield = seg_shield | feat_shield
        if existing_shield is not None:
            shield = shield | np.asarray(existing_shield, dtype=bool)
        return shield, dist_map

    def expand_shield(
        self,
        current_shield: np.ndarray,
        source_image: np.ndarray,
        refined_image: np.ndarray,
        reference_image: Optional[np.ndarray] = None,
        same_modality: bool = True,
        ignore_drift_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ref_img = reference_image if reference_image is not None else source_image
        use_same_mod = same_modality if reference_image is not None else False
        dist_map = self.feature_distance(
            reference_image=ref_img,
            target_image=refined_image,
            same_modality=use_same_mod,
        )
        drift = dist_map > self.tau_feat
        if ignore_drift_mask is not None:
            drift = drift & (~np.asarray(ignore_drift_mask, dtype=bool))
        return np.asarray(current_shield, dtype=bool) | drift

    def evaluate(
        self,
        source_image: np.ndarray,
        synthesized_image: np.ndarray,
        masks: Dict[str, np.ndarray],
        error_mask: np.ndarray,
        existing_shield: Optional[np.ndarray] = None,
        reference_image: Optional[np.ndarray] = None,
        same_modality: bool = False,
        ignore_drift_mask: Optional[np.ndarray] = None,
    ) -> DiagnosticianReport:
        shield, dist_map = self.build_shield(
            source_image=source_image,
            synthesized_image=synthesized_image,
            masks=masks,
            existing_shield=existing_shield,
            reference_image=reference_image,
            same_modality=same_modality,
            ignore_drift_mask=ignore_drift_mask,
        )
        err = np.asarray(error_mask, dtype=bool)
        err_count = int(err.sum())
        if err_count == 0:
            overlap_ratio = 0.0
        else:
            overlap_ratio = float((shield & err).sum() / float(err_count))
        return DiagnosticianReport(
            shield_mask=shield,
            feature_distance_map=dist_map,
            overlap_ratio=overlap_ratio,
            should_halt=overlap_ratio > self.overlap_stop,
        )
