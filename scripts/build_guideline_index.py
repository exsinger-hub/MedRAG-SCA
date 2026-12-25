from __future__ import annotations

import argparse
import json
from pathlib import Path

from medrag_sca import Config, GuidelineConsultant


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify a BioBERT + FAISS guideline index from a JSONL corpus."
    )
    parser.add_argument("--guidelines", required=True, help="Path to clinical guidelines JSONL.")
    parser.add_argument("--output-dir", required=True, help="Directory to write index metadata and manifest.")
    parser.add_argument("--use-pretrained-encoders", action="store_true", help="Load BioBERT + FAISS encoders.")
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = Config(device=args.device, use_pretrained_encoders=args.use_pretrained_encoders)
    consultant = GuidelineConsultant(config=cfg, guidelines_path=args.guidelines)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "guidelines_path": str(Path(args.guidelines).resolve()),
        "num_entries": len(consultant.records) if hasattr(consultant, "records") else None,
        "biobert_model": cfg.biobert_model_id,
        "use_pretrained_encoders": bool(args.use_pretrained_encoders),
    }
    (out_dir / "index_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
