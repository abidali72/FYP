"""Temporal score pooling and flagged-frame summary builders for videos."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from shared.constants import MAX_VIDEO_KEYFRAMES
from shared.contracts.vision import FlaggedVideoFrame
from shared.interfaces.vision_service import SampledFrame

PoolingMethod = Literal["single_image", "max_pool", "top_k_mean"]


def pool_frame_scores(
    scores: Sequence[float],
    *,
    method: PoolingMethod = "top_k_mean",
    top_k: int = 3,
) -> float:
    """Aggregate frame-level [0, 1] scores into a single video-level score."""
    return pool_frame_risk_and_confidence(scores, method=method, top_k=top_k)[0]


def pool_frame_risk_and_confidence(
    scores: Sequence[float],
    *,
    method: PoolingMethod,
    top_k: int,
) -> tuple[float, float]:
    """Compute the binary margin of the pooled risk before rounding either value."""
    if not scores:
        raise ValueError("Cannot pool an empty sequence of frame scores.")

    clamped = [min(1.0, max(0.0, float(s))) for s in scores]
    if method == "single_image" or len(clamped) == 1:
        risk = clamped[0]
    elif method == "max_pool":
        risk = max(clamped)
    else:
        k = max(1, min(top_k, len(clamped)))
        risk = sum(sorted(clamped, reverse=True)[:k]) / k

    # Pooling absolute margins separately can select different frames or conceal disagreement.
    return round(risk, 4), round(abs(2 * risk - 1), 4)


def build_flagged_frames(
    frame_scores: Sequence[tuple[SampledFrame, float]],
    *,
    flag_threshold: float = 0.50,
    artifact_output_dir: Path | None = None,
    artifact_stem: str = "frame",
    artifact_url_prefix: str | None = None,
) -> list[FlaggedVideoFrame]:
    """Create FlaggedVideoFrame records (and optional PNG thumbnails) for elevated scores."""
    from PIL import Image

    flagged: list[FlaggedVideoFrame] = []
    sorted_pairs = sorted(frame_scores, key=lambda pair: pair[1], reverse=True)

    for frame, score in sorted_pairs:
        if score < flag_threshold:
            continue
        if len(flagged) >= MAX_VIDEO_KEYFRAMES:
            break

        thumbnail_url: str | None = None
        if artifact_output_dir is not None:
            out_dir = Path(artifact_output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{artifact_stem}_frame_{frame.frame_index}.png"
            img = Image.fromarray(frame.rgb_array, mode="RGB")
            img.thumbnail((320, 320))
            img.save(out_dir / filename, format="PNG")
            prefix = (artifact_url_prefix or str(out_dir)).rstrip("/")
            thumbnail_url = f"{prefix}/{filename}"

        flagged.append(
            FlaggedVideoFrame(
                frame_index=frame.frame_index,
                timestamp_seconds=frame.timestamp_seconds,
                deepfake_score=round(min(1.0, max(0.0, float(score))), 4),
                thumbnail_url=thumbnail_url,
            )
        )

    flagged.sort(key=lambda item: item.frame_index)
    return flagged
