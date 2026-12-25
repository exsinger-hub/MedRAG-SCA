from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import Config, normalize_modality
from .critics import (
    AnatomistCritic,
    DiagnosticianCritic,
    GeometricFailsafe,
    RadiologistCritic,
)
from .diffusion import (
    ConditionalDiffusionSynthesizer,
    DiffusionSynthesizer,
    StableDiffusionV21Synthesizer,
)
from .knowledge import ProtocolKnowledgeBase, RetrievedDocument
from .protocol import (
    ConstraintExtractor,
    ProtocolConditioner,
    ProtocolGraph,
    hinge_protocol_loss_numpy,
)
from .segmentation import GMMTissueSegmenter, MedSAMSegmenter, Segmenter


@dataclass
class RoundRecord:
    round_idx: int
    s_A: float
    s_R: float
    s_C: float
    hinge_loss: float
    sigma: float
    error_pixels: int
    shield_pixels: int
    target_pixels: int
    unstable_regions: List[str] = field(default_factory=list)
    reduced_confidence: bool = False
    violated_pairs: List[Tuple[str, str]] = field(default_factory=list)
    guidance_steps_applied: List[int] = field(default_factory=list)


@dataclass
class SynthesisResult:
    image: np.ndarray
    source_mod: str
    target_mod: str
    pathology: str
    protocol_graph: ProtocolGraph
    retrieved_docs: List[RetrievedDocument]
    final_pas: float
    final_s_R: float
    final_s_C: float
    stop_reason: str
    reduced_confidence: bool
    history: List[RoundRecord] = field(default_factory=list)
    final_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    shield_mask: Optional[np.ndarray] = None
    initial_guidance_steps: List[int] = field(default_factory=list)
    initial_image: Optional[np.ndarray] = None


class MedRAGSCA:
    def __init__(
        self,
        config: Optional[Config] = None,
        knowledge_base: Optional[ProtocolKnowledgeBase] = None,
        constraint_extractor: Optional[ConstraintExtractor] = None,
        conditioner: Optional[ProtocolConditioner] = None,
        segmenter: Optional[Segmenter] = None,
        diffusion_model: Optional[DiffusionSynthesizer] = None,
        anatomist: Optional[AnatomistCritic] = None,
        radiologist: Optional[RadiologistCritic] = None,
        diagnostician: Optional[DiagnosticianCritic] = None,
        atlas_prior: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.config = config or Config()
        self.knowledge_base = knowledge_base or ProtocolKnowledgeBase.from_jsonl(
            self.config.guidelines_path, config=self.config
        )
        self.constraint_extractor = constraint_extractor or ConstraintExtractor(config=self.config)
        self.conditioner = conditioner or ProtocolConditioner(
            lambda_cond=self.config.lambda_cond,
            device=self.config.device,
        )
        if segmenter is not None:
            self.segmenter = segmenter
        elif self.config.medsam_checkpoint is not None:
            self.segmenter = MedSAMSegmenter(
                checkpoint_path=self.config.medsam_checkpoint,
                device=self.config.device,
            )
        else:
            self.segmenter = GMMTissueSegmenter(seed=self.config.seed)

        if diffusion_model is not None:
            self.diffusion_model = diffusion_model
        else:
            has_sd_weights = any(
                p is not None
                for p in (
                    self.config.finetuned_unet_path,
                    self.config.lora_weights_path,
                    self.config.controlnet_path,
                )
            )
            if self.config.diffusion_backend == "sd21" or (
                self.config.diffusion_backend == "auto" and has_sd_weights
            ):
                self.diffusion_model = StableDiffusionV21Synthesizer(config=self.config)
            else:
                self.diffusion_model = ConditionalDiffusionSynthesizer(config=self.config)
        self.anatomist = anatomist or AnatomistCritic(config=self.config)
        self.radiologist = radiologist or RadiologistCritic(config=self.config)
        self.diagnostician = diagnostician or DiagnosticianCritic(config=self.config)
        self.atlas_prior = atlas_prior

    def synthesize(
        self,
        source_image: np.ndarray,
        source_mod: str,
        target_mod: str,
        pathology: str = "glioma",
        prior_seg: Optional[np.ndarray] = None,
        base_prompt: Optional[str] = None,
        source_masks: Optional[Dict[str, np.ndarray]] = None,
        atlas_prior: Optional[Dict[str, np.ndarray]] = None,
    ) -> SynthesisResult:
        src_mod = normalize_modality(source_mod)
        tgt_mod = normalize_modality(target_mod)
        src_img = np.asarray(source_image, dtype=np.float32)

        retrieved_docs = self.knowledge_base.retrieve(
            source_mod=src_mod,
            target_mod=tgt_mod,
            pathology=pathology,
            top_k=self.config.top_k,
        )
        graph = self.constraint_extractor.extract_graph(retrieved_docs, target_mod=tgt_mod)
        prompt_base = base_prompt or self.conditioner.build_base_prompt(src_mod, tgt_mod, pathology)
        enhanced_prompt = self.conditioner.build_enhanced_prompt(prompt_base, graph)

        anchored_masks = (
            {k: np.asarray(v, dtype=np.float32).copy() for k, v in source_masks.items()}
            if source_masks is not None
            else self.segmenter.segment(src_img, modality=src_mod, prior_seg=prior_seg)
        )
        failsafe = GeometricFailsafe(
            source_masks=anchored_masks,
            config=self.config,
            atlas_prior=atlas_prior if atlas_prior is not None else self.atlas_prior,
        )

        init_out = self.diffusion_model.synthesize(
            source_image=src_img,
            source_mod=src_mod,
            target_mod=tgt_mod,
            masks=anchored_masks,
            graph=graph,
            base_prompt=prompt_base,
            conditioner=self.conditioner,
        )
        initial_img = init_out.image.copy()
        current_img = init_out.image

        history: List[RoundRecord] = []
        current_shield: Optional[np.ndarray] = None
        cumulative_edited = np.zeros(src_img.shape, dtype=bool)
        stop_reason = "max_rounds"
        final_s_A = 0.0
        final_s_R = 0.0
        final_s_C = 0.0

        for round_idx in range(1, self.config.max_rounds + 1):
            if round_idx == 1:
                active_masks = {k: v.copy() for k, v in failsafe.fused_masks.items()}
                excluded: List[str] = []
                rag_suspended = False
                reduced_conf = failsafe.reduced_confidence
            else:
                pred_masks = self.segmenter.segment(current_img, modality=tgt_mod, prior_seg=prior_seg)
                fs_state = failsafe.update(pred_masks)
                active_masks = fs_state.fused_masks
                excluded = fs_state.unstable_regions
                rag_suspended = fs_state.rag_suspended
                reduced_conf = fs_state.reduced_confidence

            anat_report = self.anatomist.evaluate(
                image=current_img,
                masks=active_masks,
                graph=graph,
                excluded_regions=excluded,
            )
            s_R = self.radiologist.score(
                image=current_img,
                enhanced_prompt=enhanced_prompt,
                target_mod=tgt_mod,
                masks=active_masks,
            )
            if round_idx == 1:
                diag_report = self.diagnostician.evaluate(
                    source_image=src_img,
                    synthesized_image=current_img,
                    masks=active_masks,
                    error_mask=anat_report.error_mask,
                    existing_shield=current_shield,
                    reference_image=src_img,
                    same_modality=False,
                )
            else:
                diag_report = self.diagnostician.evaluate(
                    source_image=src_img,
                    synthesized_image=current_img,
                    masks=active_masks,
                    error_mask=anat_report.error_mask,
                    existing_shield=current_shield,
                    reference_image=initial_img,
                    same_modality=True,
                    ignore_drift_mask=cumulative_edited,
                )
            current_shield = diag_report.shield_mask

            hinge_val, _ = hinge_protocol_loss_numpy(
                image=current_img,
                masks=active_masks,
                graph=graph,
                excluded_regions=excluded,
            )
            target_mask = anat_report.error_mask & (~current_shield)
            sigma_k = self.config.adaptive_sigma(round_idx)

            final_s_A = anat_report.score
            final_s_R = s_R
            final_s_C = diag_report.overlap_ratio

            record = RoundRecord(
                round_idx=round_idx,
                s_A=anat_report.score,
                s_R=s_R,
                s_C=diag_report.overlap_ratio,
                hinge_loss=hinge_val,
                sigma=sigma_k,
                error_pixels=int(anat_report.error_mask.sum()),
                shield_pixels=int(current_shield.sum()),
                target_pixels=int(target_mask.sum()),
                unstable_regions=list(excluded),
                reduced_confidence=reduced_conf,
                violated_pairs=[(c.tissue_a, c.tissue_b) for c in anat_report.violated_constraints],
            )
            history.append(record)

            if rag_suspended:
                stop_reason = "geometric_failsafe"
                break

            if (
                anat_report.score >= self.config.tau_anatomist
                and s_R >= self.config.tau_radiologist
            ):
                stop_reason = "converged"
                break

            if diag_report.should_halt:
                stop_reason = "pathology_shield_overlap"
                break

            if round_idx == self.config.max_rounds:
                stop_reason = "max_rounds"
                break

            if not target_mask.any():
                stop_reason = "empty_target_mask"
                break

            evolved_prompt = self.conditioner.build_enhanced_prompt(
                prompt_base,
                graph,
                violated_only=anat_report.violated_constraints or graph.constraints,
            )
            refine_out = self.diffusion_model.inpaint(
                current_image=current_img,
                target_mask=target_mask,
                source_image=src_img,
                target_mod=tgt_mod,
                masks=active_masks,
                graph=graph,
                evolved_prompt=evolved_prompt,
                conditioner=self.conditioner,
                round_idx=round_idx,
                excluded_regions=excluded,
            )
            record.guidance_steps_applied = list(refine_out.guidance_steps_applied)
            current_img = refine_out.image
            cumulative_edited |= target_mask

            current_shield = self.diagnostician.expand_shield(
                current_shield=current_shield,
                source_image=src_img,
                refined_image=current_img,
                reference_image=initial_img,
                same_modality=True,
                ignore_drift_mask=cumulative_edited,
            )

        return SynthesisResult(
            image=current_img,
            source_mod=src_mod,
            target_mod=tgt_mod,
            pathology=pathology,
            protocol_graph=graph,
            retrieved_docs=retrieved_docs,
            final_pas=final_s_A,
            final_s_R=final_s_R,
            final_s_C=final_s_C,
            stop_reason=stop_reason,
            reduced_confidence=failsafe.reduced_confidence,
            history=history,
            final_masks={k: v.copy() for k, v in failsafe.fused_masks.items()},
            shield_mask=current_shield.copy() if current_shield is not None else None,
            initial_guidance_steps=list(init_out.guidance_steps_applied),
            initial_image=initial_img,
        )
