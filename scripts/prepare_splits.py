from __future__ import annotations

import argparse
import json
from typing import List, Optional

from medrag_sca.eval import create_dataset_splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic train/val/test split manifest for BraTS or IXI."
    )
    parser.add_argument("--dataset-root", required=True, help="Root directory of subject folders or slice files.")
    parser.add_argument("--output", required=True, help="Output JSON split manifest path.")
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    splits = create_dataset_splits(
        dataset_root=args.dataset_root,
        output_path=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "output": args.output,
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
