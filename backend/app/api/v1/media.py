"""Authorized derivative media serving routes with strict path confinement."""

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.core.exceptions import NotFoundError
from app.db.session import session_scope
from app.dependencies.access import bind_analysis_access
from app.dependencies.settings import SettingsDep
from app.repositories import AnalysisRepository

router = APIRouter()
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_SAFE_FRAME_FILENAME_RE = None


def _is_safe_frame_filename(filename: str) -> bool:
    import re

    global _SAFE_FRAME_FILENAME_RE
    if _SAFE_FRAME_FILENAME_RE is None:
        _SAFE_FRAME_FILENAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}_frame_\d{1,5}\.png$")
    return bool(_SAFE_FRAME_FILENAME_RE.fullmatch(filename))


def _artifact_not_found(analysis_id: UUID | None = None) -> NotFoundError:
    return NotFoundError(
        message="Requested media artifact was not found.",
        analysis_id=analysis_id,
    )


def _has_png_magic(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(len(_PNG_MAGIC)) == _PNG_MAGIC
    except OSError:
        return False


@router.get(
    "/ela/{raw_analysis_id}.png",
    include_in_schema=False,
    dependencies=[Depends(bind_analysis_access)],
)
def get_ela_heatmap(
    raw_analysis_id: str,
    settings: SettingsDep,
) -> FileResponse:
    """Serve an authorized persisted ELA PNG heatmap only for an existing Analysis."""
    try:
        analysis_uuid = UUID(raw_analysis_id)
    except ValueError as exc:
        raise _artifact_not_found() from exc

    with session_scope(settings) as db:
        record = AnalysisRepository(db).get_by_id(analysis_uuid)
        if record is None:
            raise _artifact_not_found(analysis_uuid)

    ela_root = (settings.resolve_repo_path(settings.media_storage_dir) / "ela").resolve()
    candidate = ela_root / f"{analysis_uuid}.png"
    if candidate.is_symlink():
        raise _artifact_not_found(analysis_uuid)

    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(ela_root) or not resolved_candidate.is_file():
        raise _artifact_not_found(analysis_uuid)

    if not _has_png_magic(resolved_candidate):
        raise _artifact_not_found(analysis_uuid)

    return FileResponse(
        path=resolved_candidate,
        media_type="image/png",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )


@router.get(
    "/frames/{raw_analysis_id}/{filename}",
    include_in_schema=False,
    dependencies=[Depends(bind_analysis_access)],
)
def get_flagged_frame_thumbnail(
    raw_analysis_id: str,
    filename: str,
    settings: SettingsDep,
) -> FileResponse:
    """Serve an authorized persisted flagged video frame thumbnail for an existing Analysis."""
    if not _is_safe_frame_filename(filename):
        raise _artifact_not_found()

    try:
        analysis_uuid = UUID(raw_analysis_id)
    except ValueError as exc:
        raise _artifact_not_found() from exc

    with session_scope(settings) as db:
        record = AnalysisRepository(db).get_by_id(analysis_uuid)
        if record is None:
            raise _artifact_not_found(analysis_uuid)

    frames_root = (
        settings.resolve_repo_path(settings.media_storage_dir) / "frames" / str(analysis_uuid)
    ).resolve()
    candidate = frames_root / filename
    if candidate.is_symlink():
        raise _artifact_not_found(analysis_uuid)

    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(frames_root) or not resolved_candidate.is_file():
        raise _artifact_not_found(analysis_uuid)

    if not _has_png_magic(resolved_candidate):
        raise _artifact_not_found(analysis_uuid)

    return FileResponse(
        path=resolved_candidate,
        media_type="image/png",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )


@router.get("/{invalid_path:path}", include_in_schema=False)
def reject_unmapped_media_paths(invalid_path: str) -> None:
    """Deny directory listing or unmapped media paths uniformly with 404."""
    del invalid_path
    raise _artifact_not_found()
