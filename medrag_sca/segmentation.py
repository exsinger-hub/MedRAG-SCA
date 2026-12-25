from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

from .config import ALL_REGIONS, normalize_modality

try:
    from scipy.ndimage import distance_transform_edt, label as cc_label
except ImportError:
    distance_transform_edt = None
    cc_label = None

try:
    from sklearn.mixture import GaussianMixture
except ImportError:
    GaussianMixture = None

try:
    import torch
except ImportError:
    torch = None


SEQUENCE_TISSUE_ORDER: Dict[str, Tuple[str, str, str]] = {
    "t1n": ("CSF", "GM", "WM"),
    "t1c": ("CSF", "GM", "WM"),
    "t2w": ("WM", "GM", "CSF"),
    "t2f": ("CSF", "WM", "GM"),
}

FOCAL_MEDSAM_REGIONS: Tuple[str, ...] = ("CSF", "Core", "Edema")


class Segmenter(Protocol):
    def segment(
        self,
        image: np.ndarray,
        modality: str,
        prior_seg: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        ...


def _empty_masks(shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    return {r: np.zeros(shape, dtype=np.float32) for r in ALL_REGIONS}


def _extract_brats_pathology(prior_seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    seg = np.asarray(prior_seg)
    core = ((seg == 1) | (seg == 3) | (seg == 4)).astype(np.float32)
    edema = (seg == 2).astype(np.float32)
    return core, edema


def _kmeans_1d(values: np.ndarray, n_clusters: int, max_iter: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32).reshape(-1)
    lo, hi = np.percentile(vals, [2.0, 98.0]).astype(np.float32)
    centers = np.linspace(lo, hi, int(n_clusters), dtype=np.float32)
    labels = np.zeros(vals.shape[0], dtype=np.int32)
    for _ in range(max_iter):
        dists = np.abs(vals[:, None] - centers[None, :])
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(int(n_clusters)):
            members = vals[labels == k]
            if members.size > 0:
                centers[k] = float(members.mean())
    return labels, centers


def _classify_1d(values: np.ndarray, n_clusters: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32).reshape(-1)
    if GaussianMixture is not None:
        gmm = GaussianMixture(
            n_components=int(n_clusters),
            covariance_type="full",
            random_state=int(seed),
            n_init=2,
        )
        labels = gmm.fit_predict(vals.reshape(-1, 1))
        centers = gmm.means_.reshape(-1)
        return labels.astype(np.int32), centers.astype(np.float32)
    return _kmeans_1d(vals, n_clusters=n_clusters)


def _connected_components(binary_mask: np.ndarray, min_pixels: int = 4) -> List[np.ndarray]:
    mask = np.asarray(binary_mask, dtype=bool)
    if not mask.any():
        return []
    components: List[np.ndarray] = []
    if cc_label is not None:
        labeled, num_features = cc_label(mask)
        for comp_id in range(1, int(num_features) + 1):
            comp = labeled == comp_id
            if int(comp.sum()) >= int(min_pixels):
                components.append(comp)
        return components

    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            pixels: List[Tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                pixels.append((cy, cx))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(pixels) >= int(min_pixels):
                comp = np.zeros_like(mask, dtype=bool)
                ys = [p[0] for p in pixels]
                xs = [p[1] for p in pixels]
                comp[ys, xs] = True
                components.append(comp)
    return components


def _component_prompts(
    comp_mask: np.ndarray,
    margin: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = comp_mask.shape
    ys, xs = np.where(comp_mask)
    x0 = max(0, int(xs.min()) - int(margin))
    y0 = max(0, int(ys.min()) - int(margin))
    x1 = min(w - 1, int(xs.max()) + int(margin))
    y1 = min(h - 1, int(ys.max()) + int(margin))
    box = np.array([x0, y0, x1, y1], dtype=np.float32)

    if distance_transform_edt is not None:
        dist = distance_transform_edt(comp_mask)
        py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
    else:
        cy = float(ys.mean())
        cx = float(xs.mean())
        idx = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        py, px = int(ys[idx]), int(xs[idx])

    point_coords: List[List[float]] = [[float(px), float(py)]]
    point_labels: List[int] = [1]

    for ny, nx in ((y0, x0), (y1, x1)):
        if not comp_mask[ny, nx]:
            point_coords.append([float(nx), float(ny)])
            point_labels.append(0)

    return (
        box,
        np.asarray(point_coords, dtype=np.float32),
        np.asarray(point_labels, dtype=np.int32),
    )


class GMMTissueSegmenter:
    def __init__(
        self,
        brain_threshold: float = 0.05,
        outlier_zscore: float = 2.6,
        seed: int = 42,
    ) -> None:
        self.brain_threshold = float(brain_threshold)
        self.outlier_zscore = float(outlier_zscore)
        self.seed = int(seed)

    def segment(
        self,
        image: np.ndarray,
        modality: str,
        prior_seg: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        img = np.asarray(image, dtype=np.float32)
        if img.ndim != 2:
            raise ValueError(f"Expected 2-D slice, got shape {img.shape}.")
        mod = normalize_modality(modality)
        masks = _empty_masks(img.shape)

        brain = img > self.brain_threshold
        if prior_seg is not None:
            core, edema = _extract_brats_pathology(prior_seg)
            masks["Core"] = core
            masks["Edema"] = edema
            normal_brain = brain & (core < 0.5) & (edema < 0.5)
        else:
            normal_brain = brain

        vals = img[normal_brain]
        if vals.size < 9:
            return masks

        labels, centers = _classify_1d(vals, n_clusters=3, seed=self.seed)
        order = np.argsort(centers)
        tissue_order = SEQUENCE_TISSUE_ORDER[mod]
        coords = np.argwhere(normal_brain)
        for rank_idx, cluster_id in enumerate(order):
            tissue_name = tissue_order[rank_idx]
            sel = coords[labels == cluster_id]
            if sel.size > 0:
                masks[tissue_name][sel[:, 0], sel[:, 1]] = 1.0

        if prior_seg is None and vals.size > 50:
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) + 1e-6
            z = (img - med) / (1.4826 * mad)
            if mod in ("t1c", "t2f"):
                outlier = (brain & (z > self.outlier_zscore)).astype(np.float32)
                masks["Core"] = outlier
                for t in ("CSF", "WM", "GM"):
                    masks[t] = masks[t] * (1.0 - outlier)

        return masks


class MedSAMSegmenter:
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model_type: str = "vit_b",
        device: str = "cpu",
        fallback_segmenter: Optional[Segmenter] = None,
        predictor=None,
        min_component_pixels: int = 6,
        brain_threshold: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type
        self.device = device
        self.min_component_pixels = int(min_component_pixels)
        self.brain_threshold = float(brain_threshold)
        self.seed = int(seed)
        self.fallback = fallback_segmenter or GMMTissueSegmenter(
            brain_threshold=self.brain_threshold,
            seed=self.seed,
        )
        self._predictor = predictor
        self.backend = "medsam" if predictor is not None else "gmm_fallback"

        if (
            self._predictor is None
            and checkpoint_path is not None
            and Path(checkpoint_path).exists()
            and torch is not None
        ):
            try:
                from segment_anything import SamPredictor, sam_model_registry

                sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
                sam.to(device=device)
                sam.eval()
                self._predictor = SamPredictor(sam)
                self.backend = "medsam"
            except Exception:
                self._predictor = None
                self.backend = "gmm_fallback"

    def _segment_parenchyma_gm_wm(
        self,
        img: np.ndarray,
        mod: str,
        parenchyma_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        gm_out = np.zeros(img.shape, dtype=np.float32)
        wm_out = np.zeros(img.shape, dtype=np.float32)
        vals = img[parenchyma_mask]
        if vals.size < 4:
            return gm_out, wm_out

        labels, centers = _classify_1d(vals, n_clusters=2, seed=self.seed)
        order = np.argsort(centers)
        tissue_seq = SEQUENCE_TISSUE_ORDER[mod]
        gm_wm_order = [t for t in tissue_seq if t in ("GM", "WM")]
        coords = np.argwhere(parenchyma_mask)

        for rank_idx, cluster_id in enumerate(order):
            tissue_name = gm_wm_order[rank_idx]
            sel = coords[labels == cluster_id]
            if sel.size > 0:
                if tissue_name == "GM":
                    gm_out[sel[:, 0], sel[:, 1]] = 1.0
                else:
                    wm_out[sel[:, 0], sel[:, 1]] = 1.0
        return gm_out, wm_out

    def segment(
        self,
        image: np.ndarray,
        modality: str,
        prior_seg: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        mod = normalize_modality(modality)
        base_masks = self.fallback.segment(image, modality=mod, prior_seg=prior_seg)
        if self._predictor is None:
            return base_masks

        img = np.asarray(image, dtype=np.float32)
        img_norm = np.clip((img - img.min()) / (img.max() - img.min() + 1e-8), 0.0, 1.0)
        rgb = np.repeat((img_norm * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
        self._predictor.set_image(rgb)

        refined: Dict[str, np.ndarray] = _empty_masks(img.shape)
        for region in FOCAL_MEDSAM_REGIONS:
            seed_mask = np.asarray(base_masks[region]) > 0.5
            components = _connected_components(seed_mask, min_pixels=self.min_component_pixels)
            if not components:
                refined[region] = base_masks[region].astype(np.float32)
                continue
            merged = np.zeros(img.shape, dtype=bool)
            for comp in components:
                box, pt_coords, pt_labels = _component_prompts(comp)
                pred_masks, _, _ = self._predictor.predict(
                    point_coords=pt_coords,
                    point_labels=pt_labels,
                    box=box[None, :],
                    multimask_output=False,
                )
                merged |= np.asarray(pred_masks[0]) > 0.5
            refined[region] = merged.astype(np.float32)

        brain = img > self.brain_threshold
        occupied = (
            (refined["CSF"] > 0.5)
            | (refined["Core"] > 0.5)
            | (refined["Edema"] > 0.5)
        )
        parenchyma = brain & (~occupied)
        gm_mask, wm_mask = self._segment_parenchyma_gm_wm(img, mod=mod, parenchyma_mask=parenchyma)
        refined["GM"] = gm_mask
        refined["WM"] = wm_mask
        return refined
