from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_GUIDELINES_PATH = REPO_ROOT / "data" / "sample_guidelines.jsonl"
DEFAULT_LOOKUP_TABLE_PATH = REPO_ROOT / "data" / "constraint_lookup_47.yaml"

MODALITY_ALIASES: Dict[str, str] = {
    "t1": "t1n",
    "t1n": "t1n",
    "t1w": "t1n",
    "t1-native": "t1n",
    "t1c": "t1c",
    "t1ce": "t1c",
    "t1gd": "t1c",
    "t1-contrast": "t1c",
    "t2": "t2w",
    "t2w": "t2w",
    "t2f": "t2f",
    "flair": "t2f",
    "t2-flair": "t2f",
    "t2flair": "t2f",
}

MODALITY_ORDER = ("t1n", "t1c", "t2w", "t2f")

MODALITY_TO_INDEX: Dict[str, int] = {m: i for i, m in enumerate(MODALITY_ORDER)}

MODALITY_DISPLAY_NAMES: Dict[str, str] = {
    "t1n": "native T1-weighted",
    "t1c": "post-contrast T1-weighted",
    "t2w": "T2-weighted",
    "t2f": "T2-FLAIR",
}

NORMAL_TISSUES = ("CSF", "WM", "GM")
PATHOLOGY_TISSUES = ("Core", "Edema")
ALL_REGIONS = ("CSF", "WM", "GM", "Core", "Edema")


def normalize_modality(modality: str) -> str:
    key = modality.strip().lower().replace("_", "-")
    if key not in MODALITY_ALIASES:
        raise ValueError(
            f"Unsupported MRI modality '{modality}'. "
            f"Expected one of {sorted(set(MODALITY_ALIASES.values()))}."
        )
    return MODALITY_ALIASES[key]


@dataclass
class Config:
    top_k: int = 5
    stage1_max_candidates: int = 100
    lambda_cond: float = 0.5
    grad_guidance_every: int = 5
    grad_guidance_scale: float = 0.25

    dilation_kernel: int = 5
    evidence_weights: Dict[str, float] = field(
        default_factory=lambda: {"high": 1.0, "medium": 0.7, "low": 0.4}
    )
    source_to_level: Dict[str, str] = field(
        default_factory=lambda: {"ACR": "high", "NIH": "medium", "MedlinePlus": "low"}
    )
    source_priority: Dict[str, int] = field(
        default_factory=lambda: {"ACR": 3, "NIH": 2, "MedlinePlus": 1}
    )

    failsafe_beta: float = 0.7
    failsafe_dice: float = 0.75
    failsafe_patience: int = 2

    tau_anatomist: float = 0.90
    tau_radiologist: float = 0.85
    tau_feature: float = 0.30
    shield_overlap_stop: float = 0.30
    radiologist_dot_scale: float = 2.5
    radiologist_logit_scale: float = 20.0
    radiologist_biomedclip_mode: str = "scaled_dot"

    max_rounds: int = 5
    repaint_steps: int = 20
    initial_denoise_steps: int = 20
    sigma0: float = 0.3
    sigma_step: float = 0.1
    repaint_jump_length: int = 1

    diffusion_backend: str = "auto"
    diffusion_timesteps: int = 100
    diffusion_base_channels: int = 32
    diffusion_context_dim: int = 768
    diffusion_checkpoint: Optional[str] = None

    guidelines_path: Path = field(default_factory=lambda: DEFAULT_GUIDELINES_PATH)
    lookup_table_path: Path = field(default_factory=lambda: DEFAULT_LOOKUP_TABLE_PATH)
    biobert_model: str = "dmis-lab/biobert-base-cased-v1.1"
    sd_model_id: str = "stabilityai/stable-diffusion-2-1"
    finetuned_unet_path: Optional[str] = None
    lora_weights_path: Optional[str] = None
    controlnet_path: Optional[str] = None
    sd_source_conditioning: str = "concat"
    sd_guidance_scale: float = 2.0
    allow_unfinetuned_sd: bool = False
    biomedclip_model: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    spacy_model: str = "en_core_web_sm"
    medsam_checkpoint: Optional[str] = None
    radimagenet_weights: Optional[str] = None
    use_imagenet_fallback: bool = False

    use_pretrained_encoders: bool = False
    device: str = "cpu"
    seed: int = 42

    def adaptive_sigma(self, round_idx: int) -> float:
        k = max(0, min(int(round_idx), self.max_rounds))
        return float(self.sigma0 + self.sigma_step * (k / max(1, self.max_rounds)))
