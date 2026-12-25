from __future__ import annotations

import numpy as np

from medrag_sca import (
    ConditionalDiffusionSynthesizer,
    Config,
    MedRAGSCA,
    generate_paired_brain_phantom,
    train_conditional_diffusion,
)

try:
    import torch
except ImportError:
    torch = None


def run_demo() -> None:
    if torch is None:
        raise ImportError("examples/medrag_demo.py requires PyTorch (pip install torch).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== MedRAG-SCA End-to-End Neural Diffusion Demo (T1n -> T2w, device={device}) ===")

    train_pairs = []
    for i in range(24):
        src_i, tgt_i, _, _ = generate_paired_brain_phantom(
            size=64,
            source_mod="t1n",
            target_mod="t2w",
            seed=100 + i,
            contrast_jitter=0.02,
        )
        train_pairs.append((src_i, tgt_i, "t2w"))

    cfg = Config(
        max_rounds=5,
        repaint_steps=20,
        initial_denoise_steps=20,
        grad_guidance_every=5,
        diffusion_timesteps=100,
        diffusion_base_channels=24,
        device=device,
        seed=42,
    )

    synth = ConditionalDiffusionSynthesizer(config=cfg, apply_initial_guidance=True)
    synth, train_rep = train_conditional_diffusion(
        pairs=train_pairs,
        config=cfg,
        epochs=45,
        batch_size=8,
        lr=3e-3,
        synthesizer=synth,
        source_mod="t1n",
        pathology="glioma",
    )
    print(
        f"Trained ConditionalDiffusionUNet ({train_rep.num_parameters:,} params): "
        f"DDPM MSE loss {train_rep.initial_loss:.4f} -> {train_rep.final_loss:.4f}"
    )

    src_t1n, gt_t2w, gt_masks, brats_seg = generate_paired_brain_phantom(
        size=64,
        source_mod="t1n",
        target_mod="t2w",
        seed=999,
        contrast_jitter=0.0,
    )
    agent = MedRAGSCA(config=cfg, diffusion_model=synth)
    result = agent.synthesize(
        source_image=src_t1n,
        source_mod="t1n",
        target_mod="t2w",
        pathology="glioma",
        prior_seg=brats_seg,
        source_masks=gt_masks,
    )

    print(f"\nRetrieved {len(result.retrieved_docs)} guidelines (top-k={cfg.top_k}):")
    for rd in result.retrieved_docs:
        print(f"  [{rd.rank}] ({rd.document.source}, score={rd.score:.3f}) {rd.document.id}")

    print(f"\nExtracted Protocol Graph ({len(result.protocol_graph)} constraints):")
    for c in result.protocol_graph:
        print(
            f"  - {c.tissue_a}/{c.tissue_b} in [{c.tau_lo:.2f}, {c.tau_hi:.2f}] "
            f"(level={c.level}, source={c.source})"
        )

    print("\nRetrieve -> Verify -> Refine Trajectory:")
    for rec in result.history:
        print(
            f"  Round {rec.round_idx}: s_A={rec.s_A:.3f}, s_R={rec.s_R:.3f}, "
            f"s_C={rec.s_C:.3f}, L_prot={rec.hinge_loss:.3f}, "
            f"sigma={rec.sigma:.2f}, target_px={rec.target_pixels}, "
            f"guidance_steps={rec.guidance_steps_applied}"
        )

    tumor_mask = (gt_masks["Core"] > 0.5) | (gt_masks["Edema"] > 0.5)
    t1n_tumor_mean = float(src_t1n[tumor_mask].mean())
    init_t2w_tumor_mean = float(result.initial_image[tumor_mask].mean()) if result.initial_image is not None else 0.0
    final_t2w_tumor_mean = float(result.image[tumor_mask].mean())
    gt_t2w_tumor_mean = float(gt_t2w[tumor_mask].mean())
    refine_tumor_drift = (
        float(np.max(np.abs(result.image[tumor_mask] - result.initial_image[tumor_mask])))
        if result.initial_image is not None
        else 0.0
    )

    mu_csf = float(result.image[gt_masks["CSF"] > 0.5].mean())
    mu_wm = float(result.image[gt_masks["WM"] > 0.5].mean())
    mu_gm = float(result.image[gt_masks["GM"] > 0.5].mean())

    print(f"\nStop reason: {result.stop_reason} (reduced_confidence={result.reduced_confidence})")
    print(f"Final PAS (s_A): {result.final_pas:.3f} | Radiologist (s_R): {result.final_s_R:.3f}")
    print(f"Final Ratios: CSF/WM={mu_csf / max(mu_wm, 1e-6):.2f}, GM/WM={mu_gm / max(mu_wm, 1e-6):.2f}, CSF/GM={mu_csf / max(mu_gm, 1e-6):.2f}")
    print(
        f"Tumor intensity translation (Core|Edema mean): "
        f"T1n={t1n_tumor_mean:.3f} -> Init T2w={init_t2w_tumor_mean:.3f} -> "
        f"Final T2w={final_t2w_tumor_mean:.3f} (GT T2w={gt_t2w_tumor_mean:.3f})"
    )
    print(f"Max refinement drift inside shielded tumor (|Final T2w - Init T2w|): {refine_tumor_drift:.6f}")


if __name__ == "__main__":
    run_demo()
