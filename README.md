# MedRAG-SCA

**MedRAG-SCA: A Retrieval-Augmented Self-Correcting Agent for Clinically Compliant Cross-Modality MRI Synthesis** (MICCAI 2026)

*Feng Yuan, Yifan Gao, Haoyue Li, Xin Gao*

[![CI](https://github.com/exsinger-hub/MedRAG-SCA/actions/workflows/ci.yml/badge.svg)](https://github.com/exsinger-hub/MedRAG-SCA/actions/workflows/ci.yml)
![Venue](https://img.shields.io/badge/Venue-MICCAI%202026-26466D)
![Python](https://img.shields.io/badge/Python-3.10%2B-2E6DA4)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![License](https://img.shields.io/badge/License-MITNC--1.0-lightgrey)

---

## Overview

`medrag_sca` provides a modular PyTorch implementation of the **Retrieve–Verify–Refine** framework for protocol-compliant cross-modality brain MRI synthesis:

1. **Protocol-Aware Guideline Consultant (`medrag_sca/knowledge.py`, `medrag_sca/protocol.py`)**
   - Two-stage retrieval: metadata filtering by `(target_mod, pathology)` followed by cosine similarity ranking with **FAISS** (`IndexFlatIP`) over **BioBERT** (`dmis-lab/biobert-base-cased-v1.1`) embeddings (`top_k=5`).
   - Qualitative-to-quantitative constraint extraction via **spaCy** dependency parsing and a **47-entry intensity-ratio lookup table** (`data/constraint_lookup_47.yaml`, including 4 conservative wide-range edge-case priors), with source-credibility range intersection (`ACR > NIH > MedlinePlus`).
   - CLIP protocol-context conditioning (`lambda_cond = 0.5`) and differentiable PyTorch hinge protocol loss backpropagated every 5 denoising steps.
2. **Source-Anchored Tri-Critic Committee & Geometric Fail-safe (`medrag_sca/segmentation.py`, `medrag_sca/critics.py`)**
   - **Segmentation**: `MedSAMSegmenter` decomposes focal anatomical regions (`CSF` ventricles, `Core`, `Edema`) into connected components with per-component bounding-box and point prompts, and classifies diffuse cortical `GM` vs `WM` inside normal parenchyma via masked 2-class EM-GMM (`GMMTissueSegmenter`).
   - **Anatomist**: Normal-tissue protocol verification, 5×5 dilated violation map `M_error`, and evidence-weighted compliance score `s_A` (`{high: 1.0, medium: 0.7, low: 0.4}`).
   - **Geometric Fail-safe**: Iterative confidence fusion (`beta = 0.7`), mismatch detection (`Dice < 0.75`), and RAG suspension after `patience = 2` consecutive unstable rounds (`reduced_confidence = True`) with optional atlas prior scaffolding.
   - **Radiologist**: Global modality fidelity via **BiomedCLIP** (`tau_R = 0.85`), supporting multi-modality contrastive softmax and CLIPScore scaling modes, plus a protocol-calibrated log-ratio scorer (`CalibratedModalityScorer`).
   - **Diagnostician**: Pathology preservation shield combining dilated `{Core, Edema}` masks and per-pixel feature drift (`tau_feat = 0.30`) using **RadImageNet ResNet50** `layer4` and multi-scale structural gradient features.
3. **Diffusion Backbones, Training & Evaluation (`medrag_sca/diffusion.py`, `medrag_sca/train.py`, `medrag_sca/eval.py`, `medrag_sca/pipeline.py`)**
   - **Stable Diffusion v2.1 BraTS Backbone (`StableDiffusionV21Synthesizer`)**: Loads BraTS-finetuned **8-channel source-latent concatenated UNet** (`concat([z_t, z_src])`), LoRA adapters, or ControlNet conditioned on the source MRI slice, with CLIP cross-attention injection, autograd protocol guidance every 5 steps, and 20-step RePaint inpainting (`sigma(k) = 0.3 + 0.1 * k / K_max`). Refuses un-finetuned natural-image SD v2.1 by default (`allow_unfinetuned_sd=False`).
   - **Trainable PyTorch Conditional Diffusion UNet (`ConditionalDiffusionUNet` + `ConditionalDiffusionSynthesizer`)**: End-to-end learnable FiLM + self-attention conditional DDPM/DDIM UNet (`concat([x_t, x_src])` + sinusoidal time embedding + target modality embedding + protocol embedding) with autograd protocol guidance and 20-step RePaint.
   - **Training (`medrag_sca/train.py`, `medrag-sca train`)**: Includes `train_sd21_brats` (5-epoch `lr=1e-5` SD v2.1 8-channel concat / LoRA fine-tuning) and `train_conditional_diffusion` (DDPM training on paired slices).
   - **Dataset Splitting & Evaluation (`medrag_sca/eval.py`, `scripts/prepare_splits.py`, `scripts/eval_brats.py`)**: Deterministic train/val/test split generation and 3-D multi-slice patient-level dataset evaluation (default `M = 16` brain/lesion slices per subject volume), computing PSNR, SSIM, WT/TC/ET Dice, aggregate & per-constraint patient-level PAS (`CSF/WM`, `GM/WM`, `CSF/GM`), `s_R`, `s_C`, Wilcoxon / McNemar statistics, plus `eval_summary.json` and `per_case_metrics.csv`.

---

## Upstream Pretrained Models & Data

Pretrained weights and clinical MRI datasets are not redistributed in this repository; obtain them from their official upstream releases:

| Component | Upstream Model / Dataset | Source |
| :--- | :--- | :--- |
| Diffusion Base | Stable Diffusion v2.1 | `stabilityai/stable-diffusion-2-1` (or `sd2-community/stable-diffusion-2-1-base` / local SD v2.1 checkpoint) |
| Clinical Retriever | BioBERT v1.1 | `dmis-lab/biobert-base-cased-v1.1` (HuggingFace) |
| Radiologist Critic | BiomedCLIP | `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (OpenCLIP) |
| Anatomy Segmenter | MedSAM ViT-B | `https://github.com/bowang-lab/MedSAM` |
| Diagnostician Backbone | RadImageNet ResNet50 | `https://github.com/BMEII-AI/RadImageNet` |
| Clinical Datasets | BraTS 2024 / IXI | Synapse BraTS Challenge / Brain Development IXI |

Use `scripts/build_guideline_index.py` to build a local BioBERT + FAISS index from your institutional/licensed guideline corpus (JSONL format following `data/sample_guidelines.jsonl`). Fine-tuned BraTS SD v2.1 checkpoints are produced locally via `medrag-sca train`.

---

## Implementation & Evaluation Notes

- **Official codebase & checkpoints:** Official PyTorch implementation of MedRAG-SCA (MICCAI 2026). Pretrained backbone weights (Stable Diffusion v2.1, BioBERT, MedSAM, BiomedCLIP, and RadImageNet ResNet50) are loaded from their upstream releases; `data/sample_guidelines.jsonl` provides the JSONL schema and sample entries for local indexing (`--guidelines` accepts any custom corpus).
- **Quantitative intensity-ratio proxies:** The intervals in `data/constraint_lookup_47.yaml` are calibrated after skull-stripping, N4 bias-field correction, and percentile intensity normalization; when applying to different scanners or normalization schemes, thresholds should be calibrated on the validation split.
- **Data splits & 3-D patient-level evaluation:** Train, validation, and test splits are strictly patient-disjoint (`scripts/prepare_splits.py`). For 3-D volumes, `evaluate_brats_dataset` samples 2-D slices per subject (`--num-slices`, default `16`), computes slice-level constraint satisfaction, averages within each patient (`p_i in [0, 1]`), and aggregates across test patients with 95% confidence intervals (`scripts/eval_brats.py`, `scripts/reproduce_paper.py`).

---

## Installation

Core installation:

```bash
pip install -e .
```

Full optional clinical stack:

```bash
pip install -e ".[full]"
```

---

## Reproducible BraTS / IXI Workflow

### 1. Generate Deterministic Dataset Splits

```bash
python scripts/prepare_splits.py \
  --dataset-root /path/to/BraTS2024 \
  --n-train 1000 --n-val 151 --n-test 100 \
  --seed 42 \
  --output splits/brats2024_splits.json
```

### 2. Fine-Tune Stable Diffusion v2.1 on Paired MRI Slices

```bash
medrag-sca train \
  --backend sd21-concat \
  --dataset-root /path/to/BraTS2024 \
  --splits-json splits/brats2024_splits.json \
  --split train \
  --num-slices 16 \
  --source-mod t1n \
  --target-mod t2w \
  --sd-model-id sd2-community/stable-diffusion-2-1-base \
  --epochs 5 \
  --lr 1e-5 \
  --device cuda \
  --output checkpoints/sd21_brats_t1n_to_t2w
```

### 3. Single-Subject NIfTI Inference

```bash
python examples/run_brats_case.py \
  --source /path/to/subject-t1n.nii.gz \
  --target /path/to/subject-t2w.nii.gz \
  --seg /path/to/subject-seg.nii.gz \
  --source-mod t1n \
  --target-mod t2w \
  --finetuned-unet checkpoints/sd21_brats_t1n_to_t2w \
  --medsam-checkpoint checkpoints/medsam_vit_b.pth \
  --radimagenet-weights checkpoints/radimagenet_resnet50.pt \
  --use-pretrained-encoders \
  --device cuda \
  --output-dir outputs/subject_001
```

### 4. Dataset-Level Evaluation (PSNR / SSIM / PAS / CSV & JSON Reports)

```bash
python scripts/eval_brats.py \
  --dataset-root /path/to/BraTS2024 \
  --splits-json splits/brats2024_splits.json \
  --split test \
  --source-mod t1n \
  --target-mod t2w \
  --num-slices 16 \
  --finetuned-unet checkpoints/sd21_brats_t1n_to_t2w \
  --medsam-checkpoint checkpoints/medsam_vit_b.pth \
  --radimagenet-weights checkpoints/radimagenet_resnet50.pt \
  --use-pretrained-encoders \
  --device cuda \
  --output-dir outputs/eval_t1n_to_t2w
```

### 5. Lightweight Smoke-Test Demo (Synthetic Data, No External Checkpoints)

For CI verification and quick local sanity checks only (not a clinical benchmark):

```bash
python examples/medrag_demo.py
```

---

## Testing

```bash
python -m unittest discover -s tests -v
```

```bash
pytest -v
```

---

## Repository Structure

```text
MedRAG-SCA/
├── medrag_sca/
│   ├── config.py
│   ├── knowledge.py
│   ├── protocol.py
│   ├── diffusion.py
│   ├── train.py
│   ├── eval.py
│   ├── segmentation.py
│   ├── critics.py
│   ├── pipeline.py
│   ├── io.py
│   └── cli.py
├── scripts/
│   ├── prepare_splits.py
│   ├── build_guideline_index.py
│   ├── eval_brats.py
│   └── reproduce_paper.py
├── data/
│   ├── sample_guidelines.jsonl
│   └── constraint_lookup_47.yaml
├── examples/
│   ├── run_brats_case.py
│   └── medrag_demo.py
└── tests/
    └── test_medrag_sca.py
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@inproceedings{yuan2026medragsca,
  title     = {MedRAG-SCA: A Retrieval-Augmented Self-Correcting Agent for Clinically Compliant Cross-Modality MRI Synthesis},
  author    = {Yuan, Feng and Gao, Yifan and Li, Haoyue and Gao, Xin},
  booktitle = {International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
  year      = {2026}
}
```

## License

This project is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
