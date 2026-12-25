from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

DEFAULT_PAIRS: List[Tuple[str, str]] = [
    ("t1n", "t2w"),
    ("t1n", "t1c"),
    ("t1n", "t2f"),
    ("t2w", "t1n"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end BraTS split preparation, training, and evaluation."
    )
    parser.add_argument("--dataset-root", required=True, help="BraTS subject-folder root directory.")
    parser.add_argument("--output-root", required=True, help="Root directory for splits, checkpoints, and reports.")
    parser.add_argument("--guidelines", default="data/sample_guidelines.jsonl")
    parser.add_argument("--backend", choices=["sd21-concat", "sd21-lora", "unet"], default="sd21-concat")
    parser.add_argument("--num-slices", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    return parser


def _run(cmd: List[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = build_parser().parse_args()
    out_root = Path(args.output_root)
    splits_path = out_root / "splits" / "brats_splits.json"
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    if not splits_path.is_file():
        _run([
            sys.executable, "scripts/prepare_splits.py",
            "--dataset-root", args.dataset_root,
            "--seed", str(args.seed),
            "--output", str(splits_path),
        ])

    summary = {}
    eval_backend = "unet" if args.backend == "unet" else "sd21"
    for src_mod, tgt_mod in DEFAULT_PAIRS:
        pair_tag = f"{src_mod}_to_{tgt_mod}"
        ckpt_dir = out_root / "checkpoints" / pair_tag
        eval_dir = out_root / "eval" / pair_tag

        if not args.eval_only:
            _run([
                sys.executable, "-m", "medrag_sca.cli", "train",
                "--backend", args.backend,
                "--dataset-root", args.dataset_root,
                "--splits-json", str(splits_path),
                "--split", "train",
                "--num-slices", str(args.num_slices),
                "--source-mod", src_mod,
                "--target-mod", tgt_mod,
                "--epochs", str(args.epochs),
                "--device", args.device,
                "--output", str(ckpt_dir),
            ])

        cmd = [
            sys.executable, "scripts/eval_brats.py",
            "--dataset-root", args.dataset_root,
            "--splits-json", str(splits_path),
            "--split", "test",
            "--source-mod", src_mod,
            "--target-mod", tgt_mod,
            "--num-slices", str(args.num_slices),
            "--guidelines", args.guidelines,
            "--backend", eval_backend,
            "--device", args.device,
            "--output-dir", str(eval_dir),
        ]
        if eval_backend == "sd21":
            cmd += ["--finetuned-unet", str(ckpt_dir)]
        else:
            cmd += ["--checkpoint", str(ckpt_dir / "model.pt")]
        _run(cmd)

        summary_file = eval_dir / "eval_summary.json"
        if summary_file.is_file():
            summary[pair_tag] = json.loads(summary_file.read_text(encoding="utf-8"))

    (out_root / "paper_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
