from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import nibabel as nib
except ImportError:
    nib = None

try:
    from PIL import Image
except ImportError:
    Image = None


PathLike = Union[str, Path]


def normalize_slice(image: np.ndarray, percentile_clip: Optional[Tuple[float, float]] = None) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D slice (or RGB image), got shape {arr.shape}.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if percentile_clip is not None:
        lo_p, hi_p = percentile_clip
        nonzero = arr[arr > 0]
        if nonzero.size > 0:
            lo = float(np.percentile(nonzero, lo_p))
            hi = float(np.percentile(nonzero, hi_p))
            arr = np.clip(arr, lo, hi)
    vmin = float(arr.min())
    vmax = float(arr.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - vmin) / (vmax - vmin)).astype(np.float32)


def load_volume(path: PathLike) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")

    suffixes = "".join(p.suffixes).lower()
    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        if nib is None:
            raise ImportError(
                "Loading NIfTI files requires 'nibabel'. Install with: pip install nibabel"
            )
        return np.asarray(nib.load(str(p)).get_fdata(), dtype=np.float32)
    if suffixes.endswith(".npy"):
        return np.asarray(np.load(str(p)), dtype=np.float32)
    if suffixes.endswith(".npz"):
        archive = np.load(str(p))
        key = archive.files[0]
        return np.asarray(archive[key], dtype=np.float32)
    if suffixes.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        if Image is None:
            raise ImportError(
                "Loading image files requires 'Pillow'. Install with: pip install pillow"
            )
        return np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    raise ValueError(f"Unsupported file format: {p.name}")


def select_brain_slice_indices(
    volume: np.ndarray,
    num_slices: int = 16,
    axis: int = 2,
    seg_volume: Optional[np.ndarray] = None,
    min_foreground_fraction: float = 0.05,
    prioritize_lesion: bool = True,
) -> List[int]:
    arr = np.asarray(volume, dtype=np.float32)
    if arr.ndim == 2:
        return [0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2-D or 3-D array, got shape {arr.shape}.")

    depth = int(arr.shape[axis])
    k = max(1, min(int(num_slices), depth))
    arr_z = np.moveaxis(arr, axis, 0)
    fg_frac = np.mean(arr_z > 1e-6, axis=(1, 2))
    brain_idxs = np.where(fg_frac >= float(min_foreground_fraction))[0]
    if brain_idxs.size == 0:
        brain_idxs = np.where(fg_frac > 0.0)[0]
    if brain_idxs.size == 0:
        brain_idxs = np.arange(depth)

    candidate_idxs = brain_idxs
    if prioritize_lesion and seg_volume is not None:
        seg = np.asarray(seg_volume)
        if seg.ndim == 3 and seg.shape == arr.shape:
            seg_z = np.moveaxis(seg, axis, 0)
            lesion_idxs = np.where(np.any(seg_z > 0, axis=(1, 2)))[0]
            if lesion_idxs.size >= k:
                candidate_idxs = lesion_idxs
            elif lesion_idxs.size > 0:
                lo = int(max(brain_idxs[0], lesion_idxs[0] - (k - lesion_idxs.size)))
                hi = int(min(brain_idxs[-1], lesion_idxs[-1] + (k - lesion_idxs.size)))
                expanded = brain_idxs[(brain_idxs >= lo) & (brain_idxs <= hi)]
                if expanded.size >= lesion_idxs.size:
                    candidate_idxs = expanded

    if candidate_idxs.size <= k:
        return [int(i) for i in candidate_idxs.tolist()]
    positions = np.linspace(0, candidate_idxs.size - 1, k)
    picked = sorted({int(candidate_idxs[int(round(pos))]) for pos in positions})
    if len(picked) < k:
        for idx in candidate_idxs.tolist():
            if int(idx) not in picked:
                picked.append(int(idx))
                if len(picked) == k:
                    break
        picked.sort()
    return picked


def extract_slices(
    data: np.ndarray,
    slice_indices: Sequence[int],
    axis: int = 2,
    normalize: bool = True,
) -> List[np.ndarray]:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        return [normalize_slice(arr) if normalize else arr.copy()]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2-D or 3-D array, got shape {arr.shape}.")
    out: List[np.ndarray] = []
    for idx in slice_indices:
        sl = np.take(arr, int(idx), axis=axis)
        out.append(normalize_slice(sl) if normalize else np.asarray(sl, dtype=np.float32))
    return out


def load_slice(
    path: PathLike,
    slice_index: Optional[int] = None,
    axis: int = 2,
    normalize: bool = True,
) -> np.ndarray:
    vol = load_volume(path)
    arr = _extract_slice(vol, slice_index=slice_index, axis=axis)
    return normalize_slice(arr) if normalize else np.asarray(arr, dtype=np.float32)


def _extract_slice(data: np.ndarray, slice_index: Optional[int], axis: int) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        idx = arr.shape[axis] // 2 if slice_index is None else int(slice_index)
        return np.take(arr, idx, axis=axis)
    raise ValueError(f"Expected 2-D or 3-D array, got shape {arr.shape}.")


def save_slice(image: np.ndarray, path: PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.float32)
    suffixes = "".join(p.suffixes).lower()

    if suffixes.endswith(".npy"):
        np.save(str(p), arr)
    elif suffixes.endswith(".npz"):
        np.savez_compressed(str(p), image=arr)
    elif suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        if nib is None:
            raise ImportError(
                "Saving NIfTI files requires 'nibabel'. Install with: pip install nibabel"
            )
        nii = nib.Nifti1Image(arr[:, :, np.newaxis] if arr.ndim == 2 else arr, np.eye(4))
        nib.save(nii, str(p))
    elif suffixes.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        if Image is None:
            raise ImportError(
                "Saving image files requires 'Pillow'. Install with: pip install pillow"
            )
        norm = np.clip(arr, 0.0, 1.0)
        uint8 = (norm * 255.0).round().astype(np.uint8)
        Image.fromarray(uint8, mode="L").save(str(p))
    else:
        raise ValueError(f"Unsupported output format: {p.name}")
    return p
