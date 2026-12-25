from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import chi2, wilcoxon

from .config import normalize_modality
from .io import extract_slices, load_volume, save_slice, select_brain_slice_indices
from .pipeline import MedRAGSCA


BRATS_MODALITY_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "t1n": ("-t1n.nii.gz", "_t1n.nii.gz", "-t1.nii.gz", "_t1.nii.gz", "-t1n.npy", "_t1n.npy"),
    "t1c": ("-t1c.nii.gz", "_t1c.nii.gz", "-t1ce.nii.gz", "_t1ce.nii.gz", "-t1c.npy", "_t1c.npy"),
    "t2w": ("-t2w.nii.gz", "_t2w.nii.gz", "-t2.nii.gz", "_t2.nii.gz", "-t2w.npy", "_t2w.npy"),
    "t2f": ("-t2f.nii.gz", "_t2f.nii.gz", "-flair.nii.gz", "_flair.nii.gz", "-t2f.npy", "_t2f.npy"),
}

BRATS_SEG_SUFFIXES: Tuple[str, ...] = (
    "-seg.nii.gz",
    "_seg.nii.gz",
    "-seg.npy",
    "_seg.npy",
)


def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
    data_range: float = 1.0,
) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask) > 0.5
        if m.any():
            p = p[m]
            t = t[m]
    mse = float(np.mean((p - t) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range * data_range) / mse))


def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> float:
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = gaussian_filter(x, sigma=sigma)
    mu_y = gaussian_filter(y, sigma=sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma) - mu_x2, 0.0)
    sigma_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma) - mu_y2, 0.0)
    sigma_xy = gaussian_filter(x * y, sigma=sigma) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def _binary_dice(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    p = np.asarray(pred_bin, dtype=bool)
    g = np.asarray(gt_bin, dtype=bool)
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return 1.0
    inter = int((p & g).sum())
    return float((2.0 * inter + eps) / (denom + eps))


def compute_brats_dice(pred_seg: np.ndarray, gt_seg: np.ndarray) -> Dict[str, float]:
    p = np.asarray(pred_seg)
    g = np.asarray(gt_seg)
    wt = _binary_dice((p > 0), (g > 0))
    tc = _binary_dice((p == 1) | (p == 3) | (p == 4), (g == 1) | (g == 3) | (g == 4))
    et = _binary_dice((p == 3) | (p == 4), (g == 3) | (g == 4))
    return {"WT": wt, "TC": tc, "ET": et}


def paired_wilcoxon_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> Dict[str, float]:
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    stat, p_val = wilcoxon(a, b, zero_method="wilcox")
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "mean_diff": float(np.mean(diff)),
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + z2 / (4.0 * float(total))) / float(total)))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_test(pass_a: Sequence[bool], pass_b: Sequence[bool]) -> Dict[str, float]:
    a = np.asarray(pass_a, dtype=bool)
    b = np.asarray(pass_b, dtype=bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    total = n01 + n10
    if total == 0:
        return {"chi2": 0.0, "p_value": 1.0, "n01": 0, "n10": 0}
    stat = ((abs(n01 - n10) - 1.0) ** 2) / float(total) if abs(n01 - n10) > 0 else 0.0
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return {"chi2": float(stat), "p_value": p_val, "n01": n01, "n10": n10}


@dataclass
class CaseSpec:
    case_id: str
    source_path: Path
    target_path: Optional[Path] = None
    seg_path: Optional[Path] = None
    slice_index: Optional[int] = None
    slice_indices: Optional[Tuple[int, ...]] = None


@dataclass
class CaseEvalResult:
    case_id: str
    source_mod: str
    target_mod: str
    psnr: Optional[float]
    ssim: Optional[float]
    pas: float
    s_R: float
    s_C: float
    rounds: float
    stop_reason: str
    reduced_confidence: bool
    num_slices: int = 1
    constraint_satisfied: Dict[str, float] = field(default_factory=dict)


@dataclass
class DatasetEvalSummary:
    num_cases: int
    source_mod: str
    target_mod: str
    mean_psnr: Optional[float]
    std_psnr: Optional[float]
    mean_ssim: Optional[float]
    std_ssim: Optional[float]
    mean_pas: float
    std_pas: float
    mean_s_R: float
    mean_rounds: float
    convergence_rate: float
    failsafe_rate: float
    mean_slices_per_case: float = 1.0
    per_constraint_pas: Dict[str, Dict[str, float]] = field(default_factory=dict)
    cases: List[CaseEvalResult] = field(default_factory=list)


def _find_file_with_suffixes(directory: Path, suffixes: Sequence[str]) -> Optional[Path]:
    for item in sorted(directory.iterdir()):
        if not item.is_file():
            continue
        low = item.name.lower()
        for suf in suffixes:
            if low.endswith(suf):
                return item
    return None


def discover_brats_cases(
    dataset_root: Union[str, Path],
    source_mod: str,
    target_mod: str,
    split_ids: Optional[Iterable[str]] = None,
    slice_index: Optional[int] = None,
) -> List[CaseSpec]:
    root = Path(dataset_root)
    src_m = normalize_modality(source_mod)
    tgt_m = normalize_modality(target_mod)
    allowed = set(split_ids) if split_ids is not None else None
    cases: List[CaseSpec] = []

    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if allowed is not None and sub.name not in allowed:
            continue
        src_file = _find_file_with_suffixes(sub, BRATS_MODALITY_SUFFIXES[src_m])
        if src_file is None:
            continue
        tgt_file = _find_file_with_suffixes(sub, BRATS_MODALITY_SUFFIXES[tgt_m])
        seg_file = _find_file_with_suffixes(sub, BRATS_SEG_SUFFIXES)
        cases.append(
            CaseSpec(
                case_id=sub.name,
                source_path=src_file,
                target_path=tgt_file,
                seg_path=seg_file,
                slice_index=slice_index,
            )
        )
    return cases


def discover_paired_dir_cases(
    source_dir: Union[str, Path],
    target_dir: Optional[Union[str, Path]] = None,
    seg_dir: Optional[Union[str, Path]] = None,
    split_ids: Optional[Iterable[str]] = None,
    slice_index: Optional[int] = None,
) -> List[CaseSpec]:
    src_root = Path(source_dir)
    tgt_root = Path(target_dir) if target_dir is not None else None
    seg_root = Path(seg_dir) if seg_dir is not None else None
    allowed = set(split_ids) if split_ids is not None else None
    cases: List[CaseSpec] = []

    for src_path in sorted(src_root.iterdir()):
        if not src_path.is_file():
            continue
        if src_path.suffix.lower() not in (".npy", ".png", ".jpg", ".jpeg", ".nii", ".gz"):
            continue
        case_id = src_path.name.split(".")[0]
        if allowed is not None and case_id not in allowed and src_path.name not in allowed:
            continue
        tgt_path = (tgt_root / src_path.name) if tgt_root is not None else None
        if tgt_path is not None and not tgt_path.exists():
            tgt_path = None
        seg_path = (seg_root / src_path.name) if seg_root is not None else None
        if seg_path is not None and not seg_path.exists():
            seg_path = None
        cases.append(
            CaseSpec(
                case_id=case_id,
                source_path=src_path,
                target_path=tgt_path,
                seg_path=seg_path,
                slice_index=slice_index,
            )
        )
    return cases


def create_dataset_splits(
    dataset_root: Union[str, Path],
    output_path: Union[str, Path],
    train_ratio: float = 0.80,
    val_ratio: float = 0.12,
    n_train: Optional[int] = None,
    n_val: Optional[int] = None,
    n_test: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, List[str]]:
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    subdirs = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if subdirs:
        ids = subdirs
    else:
        ids = sorted(
            [
                p.name.split(".")[0]
                for p in root.iterdir()
                if p.is_file() and p.suffix.lower() in (".npy", ".png", ".jpg", ".jpeg", ".nii", ".gz")
            ]
        )
    if not ids:
        raise ValueError(f"No subject directories or slice files found in {root}")

    rng = np.random.default_rng(int(seed))
    perm = [ids[i] for i in rng.permutation(len(ids)).tolist()]
    total = len(perm)

    if n_train is not None and n_val is not None and n_test is not None:
        if n_train + n_val + n_test > total:
            raise ValueError(
                f"Requested split sizes ({n_train}+{n_val}+{n_test}) exceed available subjects ({total})."
            )
        c_train, c_val, c_test = int(n_train), int(n_val), int(n_test)
    else:
        c_train = max(1, int(round(total * float(train_ratio)))) if total >= 3 else max(1, total - 1)
        c_val = max(0, int(round(total * float(val_ratio)))) if total >= 3 else 0
        c_train = min(c_train, total)
        c_val = min(c_val, total - c_train)
        c_test = total - c_train - c_val

    splits = {
        "train": sorted(perm[:c_train]),
        "val": sorted(perm[c_train : c_train + c_val]),
        "test": sorted(perm[c_train + c_val : c_train + c_val + c_test]),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def evaluate_brats_dataset(
    agent: MedRAGSCA,
    cases: Sequence[CaseSpec],
    source_mod: str,
    target_mod: str,
    pathology: str = "glioma",
    output_dir: Optional[Union[str, Path]] = None,
    save_predictions: bool = False,
    num_slices: int = 16,
    slice_axis: int = 2,
    min_foreground_fraction: float = 0.05,
    prioritize_lesion: bool = True,
) -> DatasetEvalSummary:
    src_m = normalize_modality(source_mod)
    tgt_m = normalize_modality(target_mod)
    out_root = Path(output_dir) if output_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    results: List[CaseEvalResult] = []
    constraint_buckets: Dict[str, List[float]] = {}

    for spec in cases:
        src_vol = load_volume(spec.source_path)
        tgt_vol = load_volume(spec.target_path) if spec.target_path is not None else None
        seg_vol = load_volume(spec.seg_path) if spec.seg_path is not None else None

        if src_vol.ndim == 2:
            indices = [0]
        elif spec.slice_indices is not None and len(spec.slice_indices) > 0:
            indices = [int(i) for i in spec.slice_indices]
        elif spec.slice_index is not None:
            indices = [int(spec.slice_index)]
        else:
            indices = select_brain_slice_indices(
                volume=src_vol,
                num_slices=num_slices,
                axis=slice_axis,
                seg_volume=seg_vol,
                min_foreground_fraction=min_foreground_fraction,
                prioritize_lesion=prioritize_lesion,
            )

        src_slices = extract_slices(src_vol, indices, axis=slice_axis, normalize=True)
        tgt_slices = (
            extract_slices(tgt_vol, indices, axis=slice_axis, normalize=True)
            if tgt_vol is not None
            else [None] * len(src_slices)
        )
        seg_slices = (
            extract_slices(seg_vol, indices, axis=slice_axis, normalize=False)
            if seg_vol is not None
            else [None] * len(src_slices)
        )

        slice_psnrs: List[float] = []
        slice_ssims: List[float] = []
        slice_pas: List[float] = []
        slice_s_r: List[float] = []
        slice_s_c: List[float] = []
        slice_rounds: List[int] = []
        slice_stops: List[str] = []
        slice_reduced: List[bool] = []
        patient_pair_hits: Dict[str, List[float]] = {}
        pred_stack: List[np.ndarray] = []

        for sl_idx, src_img, tgt_img, prior_seg in zip(indices, src_slices, tgt_slices, seg_slices):
            syn = agent.synthesize(
                source_image=src_img,
                source_mod=src_m,
                target_mod=tgt_m,
                pathology=pathology,
                prior_seg=prior_seg,
            )
            if save_predictions:
                pred_stack.append(syn.image)

            if tgt_img is not None and tgt_img.shape == syn.image.shape:
                brain_mask = (tgt_img > 0.02) | (src_img > 0.02)
                slice_psnrs.append(compute_psnr(syn.image, tgt_img, mask=brain_mask))
                slice_ssims.append(compute_ssim(syn.image, tgt_img))

            anat = agent.anatomist.evaluate(
                image=syn.image,
                masks=syn.final_masks,
                graph=syn.protocol_graph,
            )
            violated_pairs = {(c.tissue_a, c.tissue_b) for c in anat.violated_constraints}
            for c in anat.evaluated_constraints:
                pair_key = f"{c.tissue_a}/{c.tissue_b}"
                sat = 0.0 if (c.tissue_a, c.tissue_b) in violated_pairs else 1.0
                patient_pair_hits.setdefault(pair_key, []).append(sat)

            slice_pas.append(float(syn.final_pas))
            slice_s_r.append(float(syn.final_s_R))
            slice_s_c.append(float(syn.final_s_C))
            slice_rounds.append(len(syn.history))
            slice_stops.append(syn.stop_reason)
            slice_reduced.append(bool(syn.reduced_confidence))

        if out_root is not None and save_predictions and pred_stack:
            pred_dir = out_root / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            if len(pred_stack) == 1:
                save_slice(pred_stack[0], pred_dir / f"{spec.case_id}_{tgt_m}.npy")
            else:
                pred_vol = np.stack(pred_stack, axis=-1).astype(np.float32)
                np.save(str(pred_dir / f"{spec.case_id}_{tgt_m}_slices.npy"), pred_vol)

        per_pair_patient: Dict[str, float] = {}
        for pair_key, hits in sorted(patient_pair_hits.items()):
            p_i = float(np.mean(hits))
            per_pair_patient[pair_key] = p_i
            constraint_buckets.setdefault(pair_key, []).append(p_i)

        converged_case = all(st == "converged" for st in slice_stops) if slice_stops else False
        primary_stop = "converged" if converged_case else (
            max(set(slice_stops), key=slice_stops.count) if slice_stops else "none"
        )

        results.append(
            CaseEvalResult(
                case_id=spec.case_id,
                source_mod=src_m,
                target_mod=tgt_m,
                psnr=float(np.mean(slice_psnrs)) if slice_psnrs else None,
                ssim=float(np.mean(slice_ssims)) if slice_ssims else None,
                pas=float(np.mean(slice_pas)) if slice_pas else 0.0,
                s_R=float(np.mean(slice_s_r)) if slice_s_r else 0.0,
                s_C=float(np.mean(slice_s_c)) if slice_s_c else 0.0,
                rounds=float(np.mean(slice_rounds)) if slice_rounds else 0.0,
                stop_reason=primary_stop,
                reduced_confidence=any(slice_reduced),
                num_slices=len(src_slices),
                constraint_satisfied=per_pair_patient,
            )
        )

    psnrs = [r.psnr for r in results if r.psnr is not None]
    ssims = [r.ssim for r in results if r.ssim is not None]
    pas_vals = [r.pas for r in results]
    sr_vals = [r.s_R for r in results]
    rounds_vals = [r.rounds for r in results]
    slices_vals = [r.num_slices for r in results]
    n = len(results)
    ddof = 1 if n > 1 else 0

    per_constraint_summary: Dict[str, Dict[str, float]] = {}
    for pair_key, vals in sorted(constraint_buckets.items()):
        arr = np.asarray(vals, dtype=np.float64)
        pair_ddof = 1 if arr.size > 1 else 0
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=pair_ddof))
        entry: Dict[str, float] = {
            "mean": mean_v,
            "std": std_v,
            "n": int(arr.size),
        }
        is_binary = bool(np.all((arr == 0.0) | (arr == 1.0))) and all(r.num_slices == 1 for r in results)
        if is_binary:
            ci_lo, ci_hi = wilson_ci(int(np.sum(arr >= 0.5)), int(arr.size))
        else:
            se = std_v / float(np.sqrt(max(arr.size, 1)))
            ci_lo = max(0.0, mean_v - 1.959963984540054 * se)
            ci_hi = min(1.0, mean_v + 1.959963984540054 * se)
        entry["ci95_low"] = float(ci_lo)
        entry["ci95_high"] = float(ci_hi)
        per_constraint_summary[pair_key] = entry

    summary = DatasetEvalSummary(
        num_cases=n,
        source_mod=src_m,
        target_mod=tgt_m,
        mean_psnr=float(np.mean(psnrs)) if psnrs else None,
        std_psnr=float(np.std(psnrs, ddof=1 if len(psnrs) > 1 else 0)) if psnrs else None,
        mean_ssim=float(np.mean(ssims)) if ssims else None,
        std_ssim=float(np.std(ssims, ddof=1 if len(ssims) > 1 else 0)) if ssims else None,
        mean_pas=float(np.mean(pas_vals)) if pas_vals else 0.0,
        std_pas=float(np.std(pas_vals, ddof=ddof)) if pas_vals else 0.0,
        mean_s_R=float(np.mean(sr_vals)) if sr_vals else 0.0,
        mean_rounds=float(np.mean(rounds_vals)) if rounds_vals else 0.0,
        convergence_rate=(
            float(sum(1 for r in results if r.stop_reason == "converged") / n) if n > 0 else 0.0
        ),
        failsafe_rate=(
            float(sum(1 for r in results if r.reduced_confidence) / n) if n > 0 else 0.0
        ),
        mean_slices_per_case=float(np.mean(slices_vals)) if slices_vals else 0.0,
        per_constraint_pas=per_constraint_summary,
        cases=results,
    )

    if out_root is not None:
        summary_dict = asdict(summary)
        (out_root / "eval_summary.json").write_text(
            json.dumps(summary_dict, indent=2),
            encoding="utf-8",
        )
        csv_path = out_root / "per_case_metrics.csv"
        fieldnames = [
            "case_id",
            "source_mod",
            "target_mod",
            "num_slices",
            "psnr",
            "ssim",
            "pas",
            "s_R",
            "s_C",
            "rounds",
            "stop_reason",
            "reduced_confidence",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: getattr(r, k) for k in fieldnames})

    return summary
