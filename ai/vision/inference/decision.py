"""Pure decision logic mapping neural vision probabilities to VisionResult contracts."""

from collections.abc import Sequence
from pathlib import Path

from ai.vision.config import VisionConfig
from ai.vision.models.model_card import VisionModelCard
from ai.vision.preprocessing.forensics import has_ai_generation_metadata
from ai.vision.video.aggregator import build_flagged_frames, pool_frame_scores
from shared.contracts.base import LOW_CONFIDENCE_THRESHOLD
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import ModuleStatus, RiskTier
from shared.contracts.vision import (
    DeepfakePrediction,
    ELAArtifact,
    EXIFForensics,
    FlaggedVideoFrame,
    ManipulationPrediction,
    VisionResult,
)
from shared.interfaces.vision_service import SampledFrame

FORENSIC_DISCLAIMER = (
    "Visual forensics and deepfake scores are probabilistic indicators derived from training "
    "distributions and compression/metadata artifacts; they do not establish definitive truth."
)


def score_to_risk_tier(
    score: float,
    confidence: float,
    *,
    decision_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    moderate_threshold: float = 0.40,
    high_threshold: float = 0.70,
) -> RiskTier:
    """Map a normalized [0, 1] risk score and confidence into LOW, MODERATE, or HIGH."""
    if confidence < decision_threshold:
        return RiskTier.MODERATE
    if score >= high_threshold:
        return RiskTier.HIGH
    if score >= moderate_threshold:
        return RiskTier.MODERATE
    return RiskTier.LOW


def _frame_risk_and_confidence(
    probs: Sequence[float],
    card: VisionModelCard,
    positive_polarity: str,
) -> tuple[float, float]:
    p_pos = sum(
        min(1.0, max(0.0, float(prob)))
        for label, prob in zip(card.labels, probs, strict=True)
        if card.label_polarity[label] == positive_polarity
    )
    p_pos = min(1.0, max(0.0, p_pos))
    p_neg = 1.0 - p_pos
    confidence = min(1.0, max(0.0, abs(p_pos - p_neg)))
    return p_pos, confidence


def manipulation_decision(
    frame_probs: Sequence[Sequence[float]],
    card: VisionModelCard,
    config: VisionConfig,
    *,
    is_video: bool,
) -> ManipulationPrediction:
    """Aggregate frame-level manipulation probabilities into ManipulationPrediction."""
    if not frame_probs:
        return ManipulationPrediction(status=ModuleStatus.MISSING_RESULTS)

    scored = [_frame_risk_and_confidence(probs, card, "manipulated") for probs in frame_probs]
    raw_scores = [item[0] for item in scored]
    confs = [item[1] for item in scored]

    method = config.video_aggregation if is_video else "single_image"
    manip_score = pool_frame_scores(
        raw_scores,
        method=method,
        top_k=config.top_k_frames,
    )
    confidence = (
        round(sum(confs) / float(len(confs)), 4)
        if not is_video
        else round(
            pool_frame_scores(confs, method=method, top_k=config.top_k_frames),
            4,
        )
    )
    status = (
        ModuleStatus.SUCCESS
        if confidence >= LOW_CONFIDENCE_THRESHOLD
        else ModuleStatus.LOW_CONFIDENCE
    )
    risk_tier = score_to_risk_tier(
        manip_score,
        confidence,
        decision_threshold=config.decision_confidence_threshold,
        moderate_threshold=config.moderate_risk_threshold,
        high_threshold=config.high_risk_threshold,
    )

    synthetic_suspected = False
    if card.synthetic_labels:
        syn_indices = [idx for idx, lbl in enumerate(card.labels) if lbl in card.synthetic_labels]
        syn_scores = [sum(float(p[i]) for i in syn_indices) for p in frame_probs]
        synthetic_suspected = (
            pool_frame_scores(syn_scores, method=method, top_k=config.top_k_frames)
            >= config.synthetic_suspected_threshold
        )
    else:
        synthetic_suspected = manip_score >= config.synthetic_suspected_threshold

    return ManipulationPrediction(
        status=status,
        manipulation_score=manip_score,
        risk_tier=risk_tier,
        confidence=confidence,
        is_synthetic_suspected=synthetic_suspected,
    )


def deepfake_decision(
    frame_face_probs: Sequence[tuple[SampledFrame, list[Sequence[float]]]],
    total_faces: int,
    frames_evaluated: int,
    card: VisionModelCard,
    config: VisionConfig,
    *,
    is_video: bool,
    artifact_output_dir: Path | None = None,
    artifact_stem: str = "frame",
    artifact_url_prefix: str | None = None,
) -> DeepfakePrediction:
    """Aggregate face-level deepfake probabilities across images or sampled video frames."""
    if total_faces == 0:
        return DeepfakePrediction(
            status=ModuleStatus.MISSING_RESULTS,
            faces_detected=0,
            frames_evaluated=frames_evaluated,
        )

    per_frame_scores: list[tuple[SampledFrame, float]] = []
    per_frame_confs: list[float] = []

    for frame, face_probs_list in frame_face_probs:
        if not face_probs_list:
            continue
        face_scored = [
            _frame_risk_and_confidence(probs, card, "deepfake") for probs in face_probs_list
        ]
        # Per-frame risk uses the highest-risk detected face in that frame.
        best_score, best_conf = max(face_scored, key=lambda pair: pair[0])
        per_frame_scores.append((frame, best_score))
        per_frame_confs.append(best_conf)

    if not per_frame_scores:
        return DeepfakePrediction(
            status=ModuleStatus.MISSING_RESULTS,
            faces_detected=0,
            frames_evaluated=frames_evaluated,
        )

    method = config.video_aggregation if is_video else "single_image"
    scores_only = [pair[1] for pair in per_frame_scores]
    agg_score = pool_frame_scores(
        scores_only,
        method=method,
        top_k=config.top_k_frames,
    )
    confidence = round(
        pool_frame_scores(per_frame_confs, method=method, top_k=config.top_k_frames),
        4,
    )
    status = (
        ModuleStatus.SUCCESS
        if confidence >= LOW_CONFIDENCE_THRESHOLD
        else ModuleStatus.LOW_CONFIDENCE
    )
    risk_tier = score_to_risk_tier(
        agg_score,
        confidence,
        decision_threshold=config.decision_confidence_threshold,
        moderate_threshold=config.moderate_risk_threshold,
        high_threshold=config.high_risk_threshold,
    )

    flagged = (
        build_flagged_frames(
            per_frame_scores,
            flag_threshold=config.frame_flag_threshold,
            artifact_output_dir=artifact_output_dir,
            artifact_stem=artifact_stem,
            artifact_url_prefix=artifact_url_prefix,
        )
        if is_video
        else []
    )

    return DeepfakePrediction(
        status=status,
        faces_detected=total_faces,
        frames_evaluated=frames_evaluated,
        deepfake_score=agg_score,
        risk_tier=risk_tier,
        confidence=confidence,
        aggregation_method=method,
        flagged_frames=flagged,
    )


def aggregate_vision_result(
    *,
    sampled_frame_count: int,
    ela: ELAArtifact | None,
    exif: EXIFForensics | None,
    manipulation: ManipulationPrediction,
    deepfake: DeepfakePrediction,
    config: VisionConfig,
    model_meta: ModelMetadata | None,
    sub_models: list[ModelMetadata],
    warnings: list[str],
    processing_ms: int,
    unavailable_roles: list[str],
    max_face_area_ratio: float | None = None,
    flagged_frames: Sequence[FlaggedVideoFrame] = (),
) -> VisionResult:
    """Combine active manipulation/deepfake predictions without penalizing missing models."""
    active: list[tuple[float, float, float]] = []
    if (
        manipulation.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}
        and manipulation.manipulation_score is not None
        and manipulation.confidence is not None
    ):
        active.append(
            (
                config.manipulation_weight,
                manipulation.manipulation_score,
                manipulation.confidence,
            )
        )

    if (
        deepfake.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}
        and deepfake.deepfake_score is not None
        and deepfake.confidence is not None
    ):
        active.append((config.deepfake_weight, deepfake.deepfake_score, deepfake.confidence))

    if not active:
        if unavailable_roles:
            status = ModuleStatus.UNAVAILABLE_MODEL
            reason = (
                "Required vision manipulation or deepfake model is unavailable "
                f"(missing: {', '.join(unavailable_roles)})."
            )
        elif manipulation.status == ModuleStatus.FAILURE or deepfake.status == ModuleStatus.FAILURE:
            status = ModuleStatus.FAILURE
            reason = "Vision neural inference failed."
        else:
            status = ModuleStatus.MISSING_RESULTS
            reason = "No applicable visual faces or regions could be scored."

        return VisionResult(
            status=status,
            status_reason=reason,
            confidence=None,
            model_meta=model_meta,
            sub_models=sub_models,
            warnings=warnings,
            sampled_frame_count=sampled_frame_count,
            visual_risk_score=None,
            ela=ela,
            exif=exif,
            manipulation=manipulation,
            deepfake=deepfake,
            processing_ms=processing_ms,
        )

    total_w = sum(item[0] for item in active)
    visual_risk_score = round(sum(w * score for w, score, _ in active) / total_w, 4)
    overall_conf = round(sum(w * conf for w, _, conf in active) / total_w, 4)

    ai_metadata_found = has_ai_generation_metadata(exif)
    out_warnings = list(warnings)
    if ai_metadata_found:
        out_warnings.append(
            "Explicit AI-generation or C2PA provenance metadata was found in image file metadata."
        )

    has_manip = (
        manipulation.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}
        and manipulation.manipulation_score is not None
        and manipulation.confidence is not None
    )
    has_df = (
        deepfake.status in {ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE}
        and deepfake.deepfake_score is not None
        and deepfake.confidence is not None
    )

    if has_manip and has_df:
        assert manipulation.manipulation_score is not None
        assert manipulation.confidence is not None
        assert deepfake.deepfake_score is not None
        assert deepfake.confidence is not None
        m_score = manipulation.manipulation_score
        m_conf = manipulation.confidence
        d_score = deepfake.deepfake_score
        d_conf = deepfake.confidence

        # Disjunctive aggregation: deepfake faces on authentic backgrounds OR
        # AI-generated wider scenes should not be halved by a low partner score.
        if d_score >= 0.72 or (d_score >= 0.65 and m_score >= 0.15):
            visual_risk_score = round(max(visual_risk_score, 0.85 * d_score + 0.15 * m_score), 4)
            overall_conf = round(max(overall_conf, min(1.0, d_conf * 0.9)), 4)
        elif m_score >= 0.82 and (max_face_area_ratio is None or max_face_area_ratio < 0.05):
            visual_risk_score = round(max(visual_risk_score, 0.85 * m_score + 0.15 * d_score), 4)
            overall_conf = round(max(overall_conf, min(1.0, m_conf * 0.9)), 4)
        elif max_face_area_ratio is not None and max_face_area_ratio >= 0.05 and d_score < 0.45:
            # Portrait framing often triggers whole-image smooth-skin false alarms;
            # weight the face-specific deepfake detector higher when it sees an authentic face.
            visual_risk_score = round(min(visual_risk_score, 0.15 * m_score + 0.85 * d_score), 4)

    if ai_metadata_found:
        visual_risk_score = round(max(visual_risk_score, 0.88), 4)
        overall_conf = round(max(overall_conf, 0.80), 4)

    overall_status = (
        ModuleStatus.SUCCESS
        if overall_conf >= LOW_CONFIDENCE_THRESHOLD
        else ModuleStatus.LOW_CONFIDENCE
    )

    out_warnings.append(FORENSIC_DISCLAIMER)
    combined_flagged = list(flagged_frames) if flagged_frames else list(deepfake.flagged_frames)
    return VisionResult(
        status=overall_status,
        status_reason=(
            f"Excluded unavailable vision role(s): {', '.join(unavailable_roles)}."
            if unavailable_roles
            else None
        ),
        confidence=overall_conf,
        model_meta=model_meta,
        sub_models=sub_models,
        warnings=out_warnings,
        sampled_frame_count=sampled_frame_count,
        visual_risk_score=visual_risk_score,
        ela=ela,
        exif=exif,
        manipulation=manipulation,
        deepfake=deepfake,
        flagged_frames=combined_flagged,
        processing_ms=processing_ms,
    )
