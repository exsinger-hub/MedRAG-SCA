from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from medrag_sca import (
    AnatomistCritic,
    CalibratedModalityScorer,
    ConditionalDiffusionSynthesizer,
    ConditionalDiffusionUNet,
    Config,
    ConstraintExtractor,
    ConstraintLookupTable,
    DiagnosticianCritic,
    GMMTissueSegmenter,
    GeometricFailsafe,
    GuidelineDocument,
    MedRAGSCA,
    MedSAMSegmenter,
    PairedMRISliceDataset,
    ProtocolConditioner,
    ProtocolConstraint,
    ProtocolGraph,
    ProtocolKnowledgeBase,
    RadiologistCritic,
    StableDiffusionV21Synthesizer,
    compute_brats_dice,
    compute_psnr,
    compute_ssim,
    create_dataset_splits,
    discover_brats_cases,
    evaluate_brats_dataset,
    expand_unet_conv_in_for_source_concat,
    generate_paired_brain_phantom,
    hinge_protocol_grad_numpy,
    hinge_protocol_loss,
    hinge_protocol_loss_numpy,
    mcnemar_test,
    paired_wilcoxon_test,
    predict_x0_from_model_output,
    train_conditional_diffusion,
    wilson_ci,
)
from medrag_sca.cli import main as cli_main
from medrag_sca.io import extract_slices, load_slice, load_volume, save_slice, select_brain_slice_indices

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

try:
    import diffusers
except ImportError:
    diffusers = None


def _make_phantom(
    size: int = 64,
    modality: str = "t1n",
    seed: int = 7,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    src, tgt, masks, seg = generate_paired_brain_phantom(
        size=size,
        source_mod=modality,
        target_mod=modality,
        seed=seed,
        contrast_jitter=0.0,
    )
    return src, masks, seg


class _MockSamPredictor:
    def __init__(self) -> None:
        self.image_shape: Tuple[int, int] = (0, 0)
        self.calls: List[Dict[str, object]] = []

    def set_image(self, rgb: np.ndarray) -> None:
        self.image_shape = (rgb.shape[0], rgb.shape[1])

    def predict(
        self,
        point_coords: np.ndarray = None,
        point_labels: np.ndarray = None,
        box: np.ndarray = None,
        multimask_output: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.calls.append(
            {
                "point_coords": point_coords,
                "point_labels": point_labels,
                "box": box,
            }
        )
        h, w = self.image_shape
        out = np.zeros((1, h, w), dtype=bool)
        if box is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in box[0]]
            out[0, max(0, y0) : min(h, y1 + 1), max(0, x0) : min(w, x1 + 1)] = True
        return out, np.array([0.95], dtype=np.float32), np.zeros((1, 1, 1), dtype=np.float32)


class _MockBiomedCLIP:
    def __init__(self, cosines: List[float], logit_scale_val: float = 3.2) -> None:
        assert torch is not None
        self._cosines = [float(c) for c in cosines]
        self.logit_scale = torch.tensor(float(logit_scale_val), dtype=torch.float32)

    def encode_image(self, img_tensor: "torch.Tensor") -> "torch.Tensor":
        vec = torch.zeros((1, 5), dtype=torch.float32, device=img_tensor.device)
        vec[0, 0] = 1.0
        return vec

    def encode_text(self, tokens: List[str]) -> "torch.Tensor":
        rows = []
        for idx, cos_val in enumerate(self._cosines):
            rem = float(np.sqrt(max(1e-6, 1.0 - cos_val * cos_val)))
            row = [cos_val, 0.0, 0.0, 0.0, 0.0]
            row[1 + (idx % 4)] = rem
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32)


class TestMedRAGSCA(unittest.TestCase):
    def test_config_exact_paper_hyperparameters(self) -> None:
        cfg = Config()
        self.assertEqual(cfg.top_k, 5)
        self.assertAlmostEqual(cfg.lambda_cond, 0.5)
        self.assertEqual(cfg.grad_guidance_every, 5)
        self.assertEqual(cfg.dilation_kernel, 5)
        self.assertEqual(cfg.evidence_weights, {"high": 1.0, "medium": 0.7, "low": 0.4})
        self.assertAlmostEqual(cfg.failsafe_beta, 0.7)
        self.assertAlmostEqual(cfg.failsafe_dice, 0.75)
        self.assertEqual(cfg.failsafe_patience, 2)
        self.assertAlmostEqual(cfg.tau_anatomist, 0.90)
        self.assertAlmostEqual(cfg.tau_radiologist, 0.85)
        self.assertAlmostEqual(cfg.tau_feature, 0.30)
        self.assertAlmostEqual(cfg.shield_overlap_stop, 0.30)
        self.assertEqual(cfg.max_rounds, 5)
        self.assertEqual(cfg.repaint_steps, 20)
        self.assertAlmostEqual(cfg.sigma0, 0.3)
        self.assertAlmostEqual(cfg.sigma_step, 0.1)
        self.assertAlmostEqual(cfg.adaptive_sigma(0), 0.3)
        self.assertAlmostEqual(cfg.adaptive_sigma(5), 0.4)
        self.assertEqual(cfg.sd_model_id, "stabilityai/stable-diffusion-2-1")
        self.assertFalse(cfg.allow_unfinetuned_sd)

    def test_two_stage_retrieval_and_credibility_tiebreak(self) -> None:
        kb = ProtocolKnowledgeBase.from_jsonl()
        results = kb.retrieve(source_mod="t1n", target_mod="t2w", pathology="glioma", top_k=5)
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r.document.modality, "t2w")
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

        identical_text = "On T2-weighted brain MRI, CSF is markedly hyperintense relative to WM."
        docs = [
            GuidelineDocument("m1", identical_text, "t2w", "brain", "glioma", "MedlinePlus"),
            GuidelineDocument("n1", identical_text, "t2w", "brain", "glioma", "NIH"),
            GuidelineDocument("a1", identical_text, "t2w", "brain", "glioma", "ACR"),
        ]
        tie_kb = ProtocolKnowledgeBase(docs)
        ranked = tie_kb.retrieve("t1n", "t2w", "glioma", top_k=3)
        self.assertEqual([r.document.source for r in ranked], ["ACR", "NIH", "MedlinePlus"])

    def test_lookup_table_47_entries_and_constraint_intersection(self) -> None:
        table = ConstraintLookupTable.from_yaml()
        self.assertEqual(len(table), 47)
        self.assertEqual(len(table.edge_case_entries), 4)

        lo, hi, is_edge = table.lookup("t2w", "CSF", "WM", "markedly hyperintense")
        self.assertAlmostEqual(lo, 3.50)
        self.assertAlmostEqual(hi, 4.20)
        self.assertFalse(is_edge)

        extractor = ConstraintExtractor(lookup_table=table)
        docs = [
            GuidelineDocument(
                "acr1",
                "On T2-weighted MRI, CSF is markedly hyperintense relative to WM.",
                "t2w",
                "brain",
                "glioma",
                "ACR",
            ),
            GuidelineDocument(
                "nih1",
                "On T2-weighted MRI, CSF is strongly hyperintense relative to WM and GM is mildly hyperintense relative to WM.",
                "t2w",
                "brain",
                "glioma",
                "NIH",
            ),
            GuidelineDocument(
                "med1",
                "On T2-weighted MRI, GM is isointense relative to WM.",
                "t2w",
                "brain",
                "glioma",
                "MedlinePlus",
            ),
        ]
        graph = extractor.extract_graph(docs, target_mod="t2w")
        csf_wm = graph.get("CSF", "WM")
        gm_wm = graph.get("GM", "WM")
        self.assertIsNotNone(csf_wm)
        self.assertIsNotNone(gm_wm)
        self.assertEqual(csf_wm.source, "ACR")
        self.assertAlmostEqual(csf_wm.tau_lo, 3.50)
        self.assertAlmostEqual(csf_wm.tau_hi, 4.20)
        self.assertEqual(gm_wm.source, "NIH")

    def test_eq1_protocol_conditioner_fusion(self) -> None:
        def fake_clip(text: str) -> np.ndarray:
            if text == "base":
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            if "CSF/WM" in text:
                return np.array([0.0, 2.0, 0.0, 0.0], dtype=np.float32)
            return np.array([0.0, 0.0, 4.0, 0.0], dtype=np.float32)

        graph = ProtocolGraph(
            modality="t2w",
            constraints=[
                ProtocolConstraint("CSF", "WM", 3.5, 4.2, "high", "ACR", "CSF markedly hyperintense", "t2w"),
                ProtocolConstraint("GM", "WM", 1.25, 1.65, "medium", "NIH", "GM mildly hyperintense", "t2w"),
            ],
        )
        conditioner = ProtocolConditioner(lambda_cond=0.5, text_encoder=fake_clip, embedding_dim=4)
        c_t = conditioner.compute_context("base", graph)
        expected = np.array([1.0, 0.5, 1.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(c_t, expected, atol=1e-6)

    def test_eq2_hinge_loss_gradients(self) -> None:
        img, masks, _ = _make_phantom(size=64, modality="t2w")
        violating = img.copy()
        violating[masks["CSF"] > 0.5] = 0.42
        violating[masks["WM"] > 0.5] = 0.25

        graph = ProtocolGraph(
            modality="t2w",
            constraints=[
                ProtocolConstraint("CSF", "WM", 3.5, 4.2, "high", "ACR", "CSF markedly hyperintense", "t2w"),
            ],
        )
        loss_np, grad_np = hinge_protocol_grad_numpy(violating, masks, graph)
        self.assertGreater(loss_np, 1.0)
        csf_coords = np.argwhere(masks["CSF"] > 0.5)[0]
        eps = 1e-4
        img_plus = violating.copy()
        img_plus[csf_coords[0], csf_coords[1]] += eps
        img_minus = violating.copy()
        img_minus[csf_coords[0], csf_coords[1]] -= eps
        fd = (
            hinge_protocol_loss_numpy(img_plus, masks, graph)[0]
            - hinge_protocol_loss_numpy(img_minus, masks, graph)[0]
        ) / (2 * eps)
        self.assertAlmostEqual(float(grad_np[csf_coords[0], csf_coords[1]]), fd, places=3)

        if torch is not None:
            x_t = torch.tensor(violating, dtype=torch.float32, requires_grad=True)
            loss_pt = hinge_protocol_loss(x_t, masks, graph)
            loss_pt.backward()
            self.assertIsNotNone(x_t.grad)
            self.assertAlmostEqual(float(loss_pt.item()), loss_np, places=5)
            np.testing.assert_allclose(x_t.grad.detach().cpu().numpy(), grad_np, atol=1e-4)

    def test_eq3_anatomist_weighted_score_and_dilation(self) -> None:
        img, masks, _ = _make_phantom(size=64, modality="t2w")
        img[masks["WM"] > 0.5] = 0.25
        img[masks["GM"] > 0.5] = 0.36
        img[masks["CSF"] > 0.5] = 0.45

        graph = ProtocolGraph(
            modality="t2w",
            constraints=[
                ProtocolConstraint("CSF", "WM", 3.5, 4.2, "high", "ACR", "CSF/WM", "t2w"),
                ProtocolConstraint("GM", "WM", 1.25, 1.65, "medium", "NIH", "GM/WM", "t2w"),
                ProtocolConstraint("CSF", "GM", 2.1, 3.2, "low", "MedlinePlus", "CSF/GM", "t2w"),
            ],
        )
        anat = AnatomistCritic(Config(dilation_kernel=5))
        rep = anat.evaluate(img, masks, graph)
        expected_s_a = 1.0 - (1.0 + 0.4) / (1.0 + 0.7 + 0.4)
        self.assertAlmostEqual(rep.score, expected_s_a, places=5)
        raw_union = (masks["CSF"] > 0.5) | (masks["WM"] > 0.5) | (masks["GM"] > 0.5)
        self.assertGreater(int(rep.error_mask.sum()), int(raw_union.sum()))

    def test_eq4_geometric_failsafe_fusion_and_suspension(self) -> None:
        _, masks, _ = _make_phantom(size=64, modality="t1n")
        atlas = {k: v.copy() for k, v in masks.items()}
        fs = GeometricFailsafe(source_masks=masks, config=Config(), atlas_prior=atlas)

        shifted_pred = {k: v.copy() for k, v in masks.items()}
        shifted_pred["Edema"] = np.roll(masks["Edema"], shift=20, axis=0)

        s1 = fs.update(shifted_pred)
        self.assertEqual(s1.mismatch_flags["Edema"], 1)
        self.assertIn("Edema", s1.unstable_regions)
        self.assertFalse(s1.rag_suspended)
        expected_fused = 0.7 * masks["Edema"] + 0.3 * shifted_pred["Edema"]
        np.testing.assert_allclose(s1.fused_masks["Edema"], expected_fused, atol=1e-6)

        s2 = fs.update(shifted_pred)
        self.assertTrue(s2.rag_suspended)
        self.assertTrue(s2.reduced_confidence)
        self.assertTrue(s2.used_atlas_scaffold)

    def test_eq5_radiologist_biomedclip_calibrated_softmax_and_ratio_scorer(self) -> None:
        t2w_good, masks, _ = _make_phantom(size=64, modality="t2w")
        t1n_wrong, _, _ = _make_phantom(size=64, modality="t1n")
        t2w_violating = t2w_good.copy()
        t2w_violating[masks["CSF"] > 0.5] = 0.42

        rad = RadiologistCritic(Config())
        self.assertEqual(rad.backend, "calibrated_ratio_scorer")
        prompt = "Clinical T2-weighted brain MRI: CSF markedly hyperintense relative to WM."
        s_good = rad.score(t2w_good, prompt, target_mod="t2w", masks=masks)
        s_wrong = rad.score(t1n_wrong, prompt, target_mod="t2w", masks=masks)
        s_viol = rad.score(t2w_violating, prompt, target_mod="t2w", masks=masks)
        self.assertGreater(s_good, 0.85)
        self.assertLess(s_wrong, 0.25)
        self.assertLess(s_viol, s_good)

        if torch is not None:
            mock_scaled_good = _MockBiomedCLIP(cosines=[0.37])
            rad_scaled_good = RadiologistCritic(
                Config(radiologist_biomedclip_mode="scaled_dot", radiologist_dot_scale=2.5),
                clip_model=mock_scaled_good,
                clip_tokenizer=lambda texts: texts,
            )
            self.assertEqual(rad_scaled_good.backend, "biomedclip")
            s_scaled_good = rad_scaled_good.score(t2w_good, prompt, target_mod="t2w")
            self.assertAlmostEqual(s_scaled_good, 0.925, places=4)
            self.assertGreater(s_scaled_good, 0.85)

            mock_scaled_bad = _MockBiomedCLIP(cosines=[0.24])
            rad_scaled_bad = RadiologistCritic(
                Config(radiologist_biomedclip_mode="scaled_dot", radiologist_dot_scale=2.5),
                clip_model=mock_scaled_bad,
                clip_tokenizer=lambda texts: texts,
            )
            s_scaled_bad = rad_scaled_bad.score(t1n_wrong, prompt, target_mod="t2w")
            self.assertAlmostEqual(s_scaled_bad, 0.60, places=4)
            self.assertLess(s_scaled_bad, 0.85)

            mock_good = _MockBiomedCLIP(cosines=[0.22, 0.23, 0.38, 0.24], logit_scale_val=3.2)
            rad_clip_good = RadiologistCritic(
                Config(radiologist_biomedclip_mode="contrastive_softmax"),
                clip_model=mock_good,
                clip_tokenizer=lambda texts: texts,
            )
            self.assertEqual(rad_clip_good.backend, "biomedclip")
            s_clip_good = rad_clip_good.score(t2w_good, prompt, target_mod="t2w")
            self.assertGreater(s_clip_good, 0.85)

            mock_bad = _MockBiomedCLIP(cosines=[0.37, 0.25, 0.24, 0.22], logit_scale_val=3.2)
            rad_clip_bad = RadiologistCritic(
                Config(radiologist_biomedclip_mode="contrastive_softmax"),
                clip_model=mock_bad,
                clip_tokenizer=lambda texts: texts,
            )
            s_clip_bad = rad_clip_bad.score(t1n_wrong, prompt, target_mod="t2w")
            self.assertLess(s_clip_bad, 0.25)

    def test_eq6_7_diagnostician_no_random_resnet_and_cross_modal_invariance(self) -> None:
        src_t1n, tgt_t2w, masks, _ = generate_paired_brain_phantom(
            size=64, source_mod="t1n", target_mod="t2w", seed=11
        )
        diag = DiagnosticianCritic(Config(tau_feature=0.30, shield_overlap_stop=0.30))
        self.assertEqual(diag.backend, "structural_gradient")
        self.assertNotIn("offline", diag.backend)

        normal_err = (masks["CSF"] > 0.5) | (masks["WM"] > 0.5)
        rep_clean_cross = diag.evaluate(
            source_image=src_t1n,
            synthesized_image=tgt_t2w,
            masks=masks,
            error_mask=normal_err,
            reference_image=src_t1n,
            same_modality=False,
        )
        self.assertLess(rep_clean_cross.overlap_ratio, 0.30)
        self.assertFalse(rep_clean_cross.should_halt)

        tumor_err = (masks["Core"] > 0.5) | (masks["Edema"] > 0.5)
        rep_tumor = diag.evaluate(
            source_image=src_t1n,
            synthesized_image=tgt_t2w,
            masks=masks,
            error_mask=tumor_err,
            reference_image=src_t1n,
            same_modality=False,
        )
        self.assertGreater(rep_tumor.overlap_ratio, 0.30)
        self.assertTrue(rep_tumor.should_halt)

        drifted = tgt_t2w.copy()
        drifted[10:22, 10:22] = 0.96
        expanded = diag.expand_shield(
            current_shield=rep_clean_cross.shield_mask,
            source_image=src_t1n,
            refined_image=drifted,
            reference_image=tgt_t2w,
            same_modality=True,
        )
        self.assertGreater(int(expanded.sum()), int(rep_clean_cross.shield_mask.sum()))

    def test_medsam_per_component_prompts_and_masked_gm_wm_separation(self) -> None:
        img, gt_masks, seg = _make_phantom(size=96, modality="t1n", seed=12)
        mock_pred = _MockSamPredictor()
        medsam = MedSAMSegmenter(predictor=mock_pred, min_component_pixels=6)
        self.assertEqual(medsam.backend, "medsam")

        pred = medsam.segment(img, modality="t1n", prior_seg=seg)
        self.assertGreaterEqual(len(mock_pred.calls), 4)
        for call in mock_pred.calls:
            box = call["box"][0]
            box_w = float(box[2] - box[0])
            box_h = float(box[3] - box[1])
            self.assertLess(box_w, 60.0)
            self.assertLess(box_h, 60.0)
            self.assertIsNotNone(call["point_coords"])
            self.assertIn(1, call["point_labels"])

        self.assertGreater(float(pred["GM"].sum()), 0.0)
        self.assertGreater(float(pred["WM"].sum()), 0.0)
        self.assertLess(float(img[pred["GM"] > 0.5].mean()), float(img[pred["WM"] > 0.5].mean()))

    @unittest.skipIf(torch is None, "PyTorch required for neural diffusion tests")
    def test_sd21_conv_in_expansion_and_unfinetuned_guard(self) -> None:
        class _DummyUNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv_in = nn.Conv2d(4, 16, kernel_size=3, padding=1)
                self.config = {"in_channels": 4}

        dummy = _DummyUNet()
        orig_w = dummy.conv_in.weight.detach().clone()
        expand_unet_conv_in_for_source_concat(dummy, extra_channels=4)
        self.assertEqual(dummy.conv_in.in_channels, 8)
        self.assertTrue(torch.allclose(dummy.conv_in.weight[:, :4], orig_w))
        self.assertAlmostEqual(float(dummy.conv_in.weight[:, 4:].abs().max().item()), 0.0)

        class _FrozenConfigUNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv_in = nn.Conv2d(4, 16, kernel_size=3, padding=1)
                self._registered: Dict[str, int] = {"in_channels": 4}

            def register_to_config(self, **kwargs) -> None:
                self._registered.update(kwargs)

        frozen = _FrozenConfigUNet()
        expand_unet_conv_in_for_source_concat(frozen, extra_channels=4)
        self.assertEqual(frozen.conv_in.in_channels, 8)
        self.assertEqual(frozen._registered["in_channels"], 8)

        x0 = torch.tensor([[[[0.25, -0.5], [0.8, 0.1]]]], dtype=torch.float32)
        eps = torch.tensor([[[[-0.4, 0.3], [0.2, -0.7]]]], dtype=torch.float32)
        ab = torch.tensor(0.64, dtype=torch.float32)
        zt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
        vel = torch.sqrt(ab) * eps - torch.sqrt(1.0 - ab) * x0
        x0_eps = predict_x0_from_model_output(zt, eps, ab, prediction_type="epsilon")
        x0_vel = predict_x0_from_model_output(zt, vel, ab, prediction_type="v_prediction")
        self.assertTrue(torch.allclose(x0_eps, x0, atol=1e-5))
        self.assertTrue(torch.allclose(x0_vel, x0, atol=1e-5))

        if diffusers is not None:
            with self.assertRaises(RuntimeError):
                StableDiffusionV21Synthesizer(config=Config(allow_unfinetuned_sd=False))

    @unittest.skipIf(torch is None, "PyTorch required for neural diffusion tests")
    def test_conditional_diffusion_unet_training_repaint_and_end_to_end(self) -> None:
        pairs = []
        for i in range(8):
            src_i, tgt_i, _, _ = generate_paired_brain_phantom(
                size=64, source_mod="t1n", target_mod="t2w", seed=200 + i
            )
            pairs.append((src_i, tgt_i, "t2w"))

        cfg = Config(
            max_rounds=5,
            repaint_steps=20,
            initial_denoise_steps=16,
            grad_guidance_every=5,
            diffusion_timesteps=80,
            diffusion_base_channels=16,
            seed=42,
        )
        synth, report = train_conditional_diffusion(
            pairs=pairs,
            config=cfg,
            epochs=18,
            batch_size=4,
            lr=3e-3,
        )
        self.assertGreater(report.num_parameters, 50_000)
        self.assertLess(report.final_loss, report.initial_loss)

        src_t1n, gt_t2w, gt_masks, brats_seg = generate_paired_brain_phantom(
            size=64, source_mod="t1n", target_mod="t2w", seed=200
        )
        graph = ProtocolGraph(
            modality="t2w",
            constraints=[
                ProtocolConstraint("CSF", "WM", 3.5, 4.2, "high", "ACR", "CSF/WM", "t2w"),
            ],
        )
        violating = gt_t2w.copy()
        violating[gt_masks["CSF"] > 0.5] = 0.45
        loss_before, _ = hinge_protocol_loss_numpy(violating, gt_masks, graph)

        conditioner = ProtocolConditioner(lambda_cond=0.5)
        target_mask = (gt_masks["CSF"] > 0.5) | (gt_masks["WM"] > 0.5)
        inpaint_out = synth.inpaint(
            current_image=violating,
            target_mask=target_mask,
            source_image=src_t1n,
            target_mod="t2w",
            masks=gt_masks,
            graph=graph,
            evolved_prompt="Clinical T2-weighted brain MRI",
            conditioner=conditioner,
            round_idx=1,
        )
        self.assertEqual(inpaint_out.guidance_steps_applied, [5, 10, 15, 20])
        self.assertEqual(inpaint_out.backend, "conditional_diffusion_unet_repaint")
        loss_after, _ = hinge_protocol_loss_numpy(inpaint_out.image, gt_masks, graph)
        self.assertLess(loss_after, loss_before)

        tumor = (gt_masks["Core"] > 0.5) | (gt_masks["Edema"] > 0.5)
        np.testing.assert_allclose(inpaint_out.image[tumor], violating[tumor], atol=1e-6)

        agent = MedRAGSCA(config=cfg, diffusion_model=synth)
        res = agent.synthesize(
            source_image=src_t1n,
            source_mod="t1n",
            target_mod="t2w",
            pathology="glioma",
            prior_seg=brats_seg,
            source_masks=gt_masks,
        )
        self.assertIsNotNone(res.initial_image)
        self.assertGreaterEqual(len(res.history), 1)
        np.testing.assert_allclose(res.image[tumor], res.initial_image[tumor], atol=1e-6)
        self.assertGreater(float(res.initial_image[tumor].mean()), float(src_t1n[tumor].mean()) + 0.08)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "unet.pt"
            synth.save_checkpoint(ckpt_path)
            in_path = Path(tmpdir) / "src_t1n.npy"
            seg_path = Path(tmpdir) / "seg.npy"
            out_path = Path(tmpdir) / "synth_t2w.png"
            report_path = Path(tmpdir) / "report.json"

            save_slice(src_t1n, in_path)
            save_slice(brats_seg.astype(np.float32), seg_path)
            rc = cli_main(
                [
                    "synthesize",
                    "--input",
                    str(in_path),
                    "--output",
                    str(out_path),
                    "--source-mod",
                    "t1n",
                    "--target-mod",
                    "t2w",
                    "--pathology",
                    "glioma",
                    "--prior-seg",
                    str(seg_path),
                    "--checkpoint",
                    str(ckpt_path),
                    "--report-json",
                    str(report_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            self.assertTrue(report_path.exists())
            loaded = load_slice(out_path, normalize=True)
            self.assertEqual(loaded.shape, src_t1n.shape)

    def test_eval_metrics_splits_and_brats_discovery(self) -> None:
        src, tgt, _, seg = generate_paired_brain_phantom(size=64, source_mod="t1n", target_mod="t2w", seed=31)
        self.assertGreater(compute_psnr(tgt, tgt), 99.0)
        self.assertAlmostEqual(compute_ssim(tgt, tgt), 1.0, places=4)
        self.assertLess(compute_ssim(src, tgt), 0.90)

        dice_exact = compute_brats_dice(seg, seg)
        self.assertAlmostEqual(dice_exact["WT"], 1.0, places=5)
        self.assertAlmostEqual(dice_exact["TC"], 1.0, places=5)
        self.assertAlmostEqual(dice_exact["ET"], 1.0, places=5)

        w = paired_wilcoxon_test([0.90, 0.92, 0.94, 0.91, 0.95], [0.78, 0.80, 0.79, 0.81, 0.77])
        self.assertGreater(w["mean_diff"], 0.10)
        mc = mcnemar_test([True, True, True, False, True], [False, False, True, False, False])
        self.assertEqual(mc["n10"], 3)
        ci_lo, ci_hi = wilson_ci(96, 100)
        self.assertGreater(ci_lo, 0.89)
        self.assertLess(ci_hi, 0.99)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "brats"
            for idx in range(6):
                case_dir = root / f"Subject-{idx:03d}"
                case_dir.mkdir(parents=True)
                s_i, t_i, _, seg_i = generate_paired_brain_phantom(
                    size=48, source_mod="t1n", target_mod="t2w", seed=50 + idx
                )
                np.save(case_dir / f"Subject-{idx:03d}-t1n.npy", s_i)
                np.save(case_dir / f"Subject-{idx:03d}-t2w.npy", t_i)
                np.save(case_dir / f"Subject-{idx:03d}-seg.npy", seg_i)

            split_path = Path(tmpdir) / "splits.json"
            splits = create_dataset_splits(root, split_path, n_train=3, n_val=1, n_test=2, seed=7)
            self.assertEqual(len(splits["train"]), 3)
            self.assertEqual(len(splits["val"]), 1)
            self.assertEqual(len(splits["test"]), 2)

            cases = discover_brats_cases(root, source_mod="t1n", target_mod="t2w", split_ids=splits["test"])
            self.assertEqual(len(cases), 2)

            if torch is not None:
                cfg = Config(diffusion_timesteps=40, diffusion_base_channels=16, initial_denoise_steps=6, repaint_steps=6, max_rounds=2)
                agent = MedRAGSCA(config=cfg)
                out_dir = Path(tmpdir) / "eval_out"
                summary = evaluate_brats_dataset(
                    agent=agent,
                    cases=cases,
                    source_mod="t1n",
                    target_mod="t2w",
                    output_dir=out_dir,
                )
                self.assertEqual(summary.num_cases, 2)
                self.assertIsNotNone(summary.mean_psnr)
                self.assertIsNotNone(summary.mean_ssim)
                self.assertTrue((out_dir / "eval_summary.json").exists())
                self.assertTrue((out_dir / "per_case_metrics.csv").exists())

    def test_3d_patient_multislice_constraint_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "brats3d"
            for subj_idx in range(3):
                sdir = root / f"Patient-{subj_idx:03d}"
                sdir.mkdir(parents=True)
                src_vol = np.zeros((48, 48, 24), dtype=np.float32)
                tgt_vol = np.zeros((48, 48, 24), dtype=np.float32)
                seg_vol = np.zeros((48, 48, 24), dtype=np.int32)
                for z in range(3, 21):
                    s_sl, t_sl, _, seg_sl = generate_paired_brain_phantom(
                        size=48, source_mod="t1n", target_mod="t2w", seed=300 + subj_idx * 30 + z
                    )
                    src_vol[:, :, z] = s_sl
                    tgt_vol[:, :, z] = t_sl
                    seg_vol[:, :, z] = seg_sl
                np.save(sdir / f"Patient-{subj_idx:03d}-t1n.npy", src_vol)
                np.save(sdir / f"Patient-{subj_idx:03d}-t2w.npy", tgt_vol)
                np.save(sdir / f"Patient-{subj_idx:03d}-seg.npy", seg_vol)

            vol0 = load_volume(root / "Patient-000" / "Patient-000-t1n.npy")
            seg0 = load_volume(root / "Patient-000" / "Patient-000-seg.npy")
            picked = select_brain_slice_indices(vol0, num_slices=16, seg_volume=seg0)
            self.assertEqual(len(picked), 16)
            self.assertTrue(all(3 <= z <= 20 for z in picked))
            self.assertEqual(len(extract_slices(vol0, picked, normalize=True)), 16)

            if torch is not None:
                train_ds = PairedMRISliceDataset.from_brats_root(
                    dataset_root=root,
                    source_mod="t1n",
                    target_mod="t2w",
                    split_ids=["Patient-000", "Patient-001"],
                    num_slices=6,
                    image_size=48,
                )
                self.assertEqual(len(train_ds), 12)
                cases = discover_brats_cases(root, source_mod="t1n", target_mod="t2w")
                self.assertEqual(len(cases), 3)
                cfg = Config(
                    diffusion_timesteps=30,
                    diffusion_base_channels=12,
                    initial_denoise_steps=4,
                    repaint_steps=4,
                    max_rounds=1,
                )
                agent = MedRAGSCA(config=cfg)
                out_dir = Path(tmpdir) / "eval3d_out"
                summary = evaluate_brats_dataset(
                    agent=agent,
                    cases=cases,
                    source_mod="t1n",
                    target_mod="t2w",
                    output_dir=out_dir,
                    num_slices=8,
                    save_predictions=True,
                )
                self.assertEqual(summary.num_cases, 3)
                self.assertAlmostEqual(summary.mean_slices_per_case, 8.0, places=4)
                for case_res in summary.cases:
                    self.assertEqual(case_res.num_slices, 8)
                    for val in case_res.constraint_satisfied.values():
                        self.assertGreaterEqual(val, 0.0)
                        self.assertLessEqual(val, 1.0)
                for stats in summary.per_constraint_pas.values():
                    self.assertEqual(stats["n"], 3)
                    self.assertIn("ci95_low", stats)
                    self.assertIn("ci95_high", stats)
                self.assertTrue((out_dir / "predictions" / "Patient-000_t2w_slices.npy").exists())


if __name__ == "__main__":
    unittest.main()
