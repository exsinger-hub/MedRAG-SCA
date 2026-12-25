from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from medrag_sca import Config, MedRAGSCA
from medrag_sca.eval import compute_psnr, compute_ssim
from medrag_sca.io import load_slice, save_slice


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MedRAG-SCA on a real NIfTI/NumPy BraTS or IXI MRI subject."
    )
    parser.add_argument("--source", required=True, help="Source MRI volume or slice (.nii/.nii.gz/.npy/.png).")
    parser.add_argument("--target", default=None, help="Optional reference target MRI for PSNR/SSIM evaluation.")
    parser.add_argument("--seg", default=None, help="Optional BraTS segmentation volume or slice.")
    parser.add_argument("--source-mod", default="t1n")
    parser.add_argument("--target-mod", default="t2w")
    parser.add_argument("--pathology", default="glioma")
    parser.add_argument("--slice-index", type=int, default=None)
    parser.add_argument("--guidelines", default=None, help="Optional custom guidelines JSONL path.")
    parser.add_argument("--finetuned-unet", default=None, help="BraTS-finetuned SD v2.1 UNet directory or checkpoint.")
    parser.add_argument("--lora-weights", default=None, help="Optional SD v2.1 LoRA weights path.")
    parser.add_argument("--sd-model-id", default=None, help="Override Stable Diffusion v2.1 base model ID or local path.")
    parser.add_argument("--checkpoint", default=None, help="Optional ConditionalDiffusionUNet checkpoint.")
    parser.add_argument("--medsam-checkpoint", default=None)
    parser.add_argument("--radimagenet-weights", default=None)
    parser.add_argument("--use-pretrained-encoders", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config(
        finetuned_unet_path=args.finetuned_unet,
        lora_weights_path=args.lora_weights,
        diffusion_checkpoint=args.checkpoint,
        medsam_checkpoint=args.medsam_checkpoint,
        radimagenet_weights=args.radimagenet_weights,
        use_pretrained_encoders=bool(args.use_pretrained_encoders),
        device=args.device,
    )
    if args.sd_model_id:
        cfg.sd_model_id = args.sd_model_id
    if args.guidelines:
        cfg.guidelines_path = Path(args.guidelines)

    src_img = load_slice(args.source, slice_index=args.slice_index, normalize=True)
    tgt_img = load_slice(args.target, slice_index=args.slice_index, normalize=True) if args.target else None
    seg_img = load_slice(args.seg, slice_index=args.slice_index, normalize=False) if args.seg else None

    agent = MedRAGSCA(config=cfg)
    res = agent.synthesize(
        source_image=src_img,
        source_mod=args.source_mod,
        target_mod=args.target_mod,
        pathology=args.pathology,
        prior_seg=seg_img,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_slice(res.image, out_dir / f"synthesized_{res.target_mod}.png")
    save_slice(res.image, out_dir / f"synthesized_{res.target_mod}.npy")

    telemetry = {
        "source_mod": res.source_mod,
        "target_mod": res.target_mod,
        "pathology": res.pathology,
        "stop_reason": res.stop_reason,
        "reduced_confidence": res.reduced_confidence,
        "final_pas": round(res.final_pas, 4),
        "final_s_R": round(res.final_s_R, 4),
        "final_s_C": round(res.final_s_C, 4),
        "rounds": len(res.history),
    }
    if tgt_img is not None and tgt_img.shape == res.image.shape:
        brain = (tgt_img > 0.02) | (src_img > 0.02)
        telemetry["psnr"] = round(compute_psnr(res.image, tgt_img, mask=brain), 4)
        telemetry["ssim"] = round(compute_ssim(res.image, tgt_img), 4)

    (out_dir / "telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(json.dumps(telemetry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
