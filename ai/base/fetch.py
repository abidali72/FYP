"""Deploy-time and startup model artifact delivery with SHA-256 verification."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ai.base.registry import (
    REQUIRED_RELEASE_ROLES,
    ModelRegistry,
    RegistryEntry,
    RegistryError,
    sha256_file,
)

logger = logging.getLogger("ai.base.fetch")

WEIGHT_FILE_CANDIDATES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
)


class ModelDeliveryError(RegistryError):
    """Raised when a registered model cannot be fetched from its configured source."""


class ModelChecksumError(ModelDeliveryError):
    """Raised when model weights on disk or freshly downloaded fail SHA-256 verification."""


@dataclass(frozen=True, slots=True)
class ModelFetchResult:
    """Outcome for a single registered model role during verification/delivery."""

    role: str
    model_id: str
    status: str  # "verified" | "downloaded" | "missing"
    weights_path: Path | None
    sha256: str | None


def locate_weights_file(model_dir: Path, *, runtime: str | None = None) -> Path | None:
    """Locate the primary weights artifact inside a model directory."""
    resolved = Path(model_dir)
    if not resolved.is_dir():
        return None
    for filename in WEIGHT_FILE_CANDIDATES:
        candidate = resolved / filename
        if candidate.is_file():
            return candidate
    if runtime == "onnx" or runtime is None:
        onnx_files = sorted(p for p in resolved.glob("*.onnx") if p.is_file())
        if onnx_files:
            return onnx_files[0]
    return None


_NTFS_STAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".json",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".data",
        ".txt",
        ".model",
        ".spm",
    }
)


def stage_local_ntfs_model_dir(model_dir: Path, verified_sha256: str | None = None) -> Path:
    """Mirror a model directory from a non-local drive (e.g. Google Drive) to local NTFS cache."""
    resolved = Path(model_dir).resolve()
    if os.name != "nt":
        return model_dir

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return model_dir

    try:
        local_root = Path(local_app_data).resolve()
        if not resolved.drive or not local_root.drive:
            return model_dir
        if resolved.drive.upper() == local_root.drive.upper():
            return model_dir

        cache_tag = (verified_sha256 or "unhashed")[:16]
        cache_dir = (
            local_root / "multimodal-misinfo-fyp" / "model-cache" / f"{resolved.name}-{cache_tag}"
        )
        marker_path = cache_dir / ".verified"
        source_stat_path = cache_dir / ".source_stat"
        src_weights = locate_weights_file(resolved)
        src_stat_sig: str | None = None
        if src_weights is not None:
            st = src_weights.stat()
            src_stat_sig = f"{st.st_size}:{st.st_mtime_ns}"
        if (
            verified_sha256 is not None
            and cache_dir.is_dir()
            and marker_path.is_file()
            and marker_path.read_text(encoding="utf-8").strip() == verified_sha256
        ):
            if src_stat_sig is not None and not source_stat_path.is_file():
                try:
                    source_stat_path.write_text(src_stat_sig, encoding="utf-8")
                except OSError:
                    pass
            return cache_dir

        cache_dir.mkdir(parents=True, exist_ok=True)
        for item in resolved.iterdir():
            if not item.is_file() or item.suffix.lower() not in _NTFS_STAGE_EXTENSIONS:
                continue
            dest = cache_dir / item.name
            if not dest.is_file() or dest.stat().st_size != item.stat().st_size:
                shutil.copy2(item, dest)

        if verified_sha256 is not None:
            staged_weights = locate_weights_file(cache_dir)
            if staged_weights is None or sha256_file(staged_weights) != verified_sha256:
                return model_dir
            marker_path.write_text(verified_sha256, encoding="utf-8")
            if src_stat_sig is not None:
                source_stat_path.write_text(src_stat_sig, encoding="utf-8")

        return cache_dir
    except OSError:
        return model_dir


def resolve_verified_ntfs_model_dir(
    model_dir: Path,
    weights_path: Path,
    expected_sha256: str | None,
) -> tuple[Path, str]:
    """Return (load_dir, verified_sha256), avoiding redundant cross-drive re-hashes.

    On Windows when model_dir lives on a network/virtual drive (e.g. Google Drive)
    and an already-verified local NTFS cache copy matches both expected_sha256 and
    the source file's (size, mtime_ns), verify the fast local NTFS copy instead of
    streaming hundreds of megabytes across the virtual drive on every process boot.
    """
    resolved = Path(model_dir).resolve()
    if os.name == "nt" and expected_sha256 is not None:
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            try:
                local_root = Path(local_app_data).resolve()
                if (
                    resolved.drive
                    and local_root.drive
                    and resolved.drive.upper() != local_root.drive.upper()
                ):
                    cache_dir = (
                        local_root
                        / "multimodal-misinfo-fyp"
                        / "model-cache"
                        / f"{resolved.name}-{expected_sha256[:16]}"
                    )
                    marker_path = cache_dir / ".verified"
                    source_stat_path = cache_dir / ".source_stat"
                    staged_weights = locate_weights_file(cache_dir)
                    src_stat = weights_path.stat()
                    src_stat_sig = f"{src_stat.st_size}:{src_stat.st_mtime_ns}"
                    if (
                        staged_weights is not None
                        and marker_path.is_file()
                        and marker_path.read_text(encoding="utf-8").strip() == expected_sha256
                        and (
                            not source_stat_path.is_file()
                            or source_stat_path.read_text(encoding="utf-8").strip() == src_stat_sig
                        )
                        and sha256_file(staged_weights) == expected_sha256
                    ):
                        if not source_stat_path.is_file():
                            source_stat_path.write_text(src_stat_sig, encoding="utf-8")
                        return cache_dir, expected_sha256
            except OSError:
                pass
    actual_sha = sha256_file(weights_path)
    load_dir = (
        stage_local_ntfs_model_dir(model_dir, actual_sha)
        if expected_sha256 is None or actual_sha == expected_sha256
        else model_dir
    )
    return load_dir, actual_sha


def verify_entry_weights(registry: ModelRegistry, role: str) -> Path:
    """Verify that the registered role exists locally and matches its registry SHA-256."""
    entry = registry.get(role)
    if entry is None:
        raise RegistryError(
            f"Model role '{role}' is not registered in '{registry.artifacts_root}'."
        )
    target_dir = registry.resolve_path(entry)
    weights_path = locate_weights_file(target_dir, runtime=entry.runtime)
    if weights_path is None:
        raise ModelDeliveryError(
            f"Weights file missing for registered role '{role}' in '{target_dir}'."
        )
    if entry.weights_sha256 is not None:
        _, actual_sha = resolve_verified_ntfs_model_dir(
            target_dir, weights_path, entry.weights_sha256
        )
        if actual_sha != entry.weights_sha256:
            raise ModelChecksumError(
                f"SHA-256 mismatch for model role '{role}' at '{weights_path}': "
                f"expected {entry.weights_sha256}, got {actual_sha}."
            )
    else:
        sha256_file(weights_path)
    return weights_path


def verify_present_models(
    registry: ModelRegistry,
    *,
    require_all: bool = False,
) -> dict[str, Path]:
    """Verify SHA-256 integrity of every registered model present on disk.

    Raises ModelChecksumError immediately if any existing weights file on disk has a
    checksum mismatch against registry.yaml, preventing tampered weights from loading.
    """
    verified: dict[str, Path] = {}
    for role, entry in registry.models.items():
        target_dir = registry.resolve_path(entry)
        weights_path = locate_weights_file(target_dir, runtime=entry.runtime)
        if weights_path is None:
            if require_all:
                raise ModelDeliveryError(
                    f"Missing weights for registered role '{role}' in '{target_dir}'."
                )
            continue
        verified[role] = verify_entry_weights(registry, role)
    return verified


def _validate_remote_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ModelDeliveryError(
            "Signed model weights URL must be a valid http:// or https:// URL."
        )
    host = parsed.netloc.lower()
    if "drive.google.com" in host or "docs.google.com" in host:
        raise ModelDeliveryError(
            "Google Drive links are not supported for automated deploy weights delivery. "
            "Use NLP_MODEL_HF_REPO (Hugging Face Hub) or a direct signed HTTP(S) URL."
        )
    return raw_url.strip()


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ModelDeliveryError(
                    f"Unsafe non-regular archive entry '{member.name}' in '{archive_path.name}'."
                )
            target = (dest_resolved / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ModelDeliveryError(
                    f"Path traversal detected in archive entry '{member.name}'."
                )
        tf.extractall(dest_resolved, filter="data")


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for info in zf.infolist():
            target = (dest_resolved / info.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ModelDeliveryError(f"Path traversal detected in zip entry '{info.filename}'.")
        zf.extractall(dest_resolved)


def _promote_unpacked_directory(staging_root: Path, entry: RegistryEntry, target_dir: Path) -> Path:
    source_root = staging_root
    if locate_weights_file(source_root, runtime=entry.runtime) is None:
        subdirs = [p for p in source_root.iterdir() if p.is_dir()]
        if len(subdirs) == 1 and locate_weights_file(subdirs[0], runtime=entry.runtime) is not None:
            source_root = subdirs[0]

    staged_weights = locate_weights_file(source_root, runtime=entry.runtime)
    if staged_weights is None:
        raise ModelDeliveryError(
            f"Downloaded artifact for '{entry.model_id}' did not contain a supported weights file "
            f"({', '.join(WEIGHT_FILE_CANDIDATES)})."
        )

    actual_sha = sha256_file(staged_weights)
    if entry.weights_sha256 is not None and actual_sha != entry.weights_sha256:
        raise ModelChecksumError(
            f"SHA-256 mismatch for downloaded model '{entry.model_id}' ({staged_weights.name}): "
            f"expected {entry.weights_sha256}, got {actual_sha}."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    for item in source_root.iterdir():
        if item.name in {".cache", ".git", "__pycache__"}:
            continue
        dest = target_dir / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)

    final_weights = target_dir / staged_weights.name
    if entry.weights_sha256 is not None and sha256_file(final_weights) != entry.weights_sha256:
        final_weights.unlink(missing_ok=True)
        raise ModelChecksumError(
            f"Post-copy SHA-256 verification failed for '{entry.model_id}' at '{final_weights}'."
        )
    return final_weights


def download_from_signed_url(
    entry: RegistryEntry,
    target_dir: Path,
    weights_url: str,
    *,
    timeout_seconds: float = 180.0,
) -> Path:
    """Download model weights or an artifact archive from a signed URL and verify SHA-256."""
    validated_url = _validate_remote_url(weights_url)
    url_path = urlparse(validated_url).path
    suffix = "".join(Path(url_path).suffixes[-2:]).lower() if url_path else ""
    base_name = Path(url_path).name or "model.safetensors"

    with tempfile.TemporaryDirectory(prefix="sentilliq-fetch-") as tmp:
        tmp_root = Path(tmp)
        download_path = tmp_root / base_name
        extract_dir = tmp_root / "unpacked"
        extract_dir.mkdir(parents=True, exist_ok=True)

        req = Request(validated_url, headers={"User-Agent": "sentilliQ-model-fetcher/1.0"})
        with (
            urlopen(req, timeout=timeout_seconds) as resp,
            download_path.open("wb") as out,
        ):
            shutil.copyfileobj(resp, out, length=1024 * 1024)

        is_tar = suffix in (".tar.gz", ".tgz") or base_name.lower().endswith(".tar")
        is_zip = suffix.endswith(".zip")
        if is_tar:
            _safe_extract_tar(download_path, extract_dir)
        elif is_zip:
            _safe_extract_zip(download_path, extract_dir)
        else:
            valid_exts = (".safetensors", ".bin", ".pt", ".onnx")
            filename = base_name if base_name.endswith(valid_exts) else "model.safetensors"
            shutil.move(str(download_path), str(extract_dir / filename))

        return _promote_unpacked_directory(extract_dir, entry, target_dir)


def download_from_hf_repo(
    entry: RegistryEntry,
    target_dir: Path,
    repo_id: str,
    *,
    hf_token: str | None = None,
) -> Path:
    """Download a snapshot from Hugging Face Hub (private or public) and verify SHA-256."""
    clean_repo = repo_id.strip()
    if not clean_repo or "/" not in clean_repo:
        raise ModelDeliveryError(
            f"Invalid Hugging Face repo identifier '{repo_id}'. Expected 'owner/model-name'."
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ModelDeliveryError(
            "huggingface_hub is required when NLP_MODEL_HF_REPO is configured."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="sentilliq-hf-") as tmp:
        staging_dir = Path(tmp) / "snapshot"
        snapshot_download(
            repo_id=clean_repo,
            local_dir=str(staging_dir),
            token=hf_token or None,
        )
        return _promote_unpacked_directory(staging_dir, entry, target_dir)


def _fetch_vision_role(role: str, entry: RegistryEntry, target_dir: Path) -> bool:
    from ai.vision.models.download import (
        download_dinov2_manipulation_baseline,
        download_mediapipe_face_detector,
        download_vit_deepfake_baseline,
        download_yunet_face_detector,
    )

    dispatch = {
        (
            "vision_face_detector",
            "mediapipe-face-detector",
        ): download_mediapipe_face_detector,
        ("vision_face_detector", "yunet-face-detector"): download_yunet_face_detector,
        (
            "vision_deepfake",
            "vit-deepfake-vs-real-baseline",
        ): download_vit_deepfake_baseline,
        (
            "vision_manipulation",
            "dinov2-forensics-guard-tiny",
        ): download_dinov2_manipulation_baseline,
    }
    downloader = dispatch.get((role, entry.model_id))
    if downloader is None:
        return False
    with tempfile.TemporaryDirectory(prefix="sentilliq-vision-") as tmp:
        downloader(Path(tmp))
        _promote_unpacked_directory(Path(tmp), entry, target_dir)
    return True


def _record_fetch_result(
    role: str,
    entry: RegistryEntry,
    *,
    status: str,
    weights_path: Path | None,
) -> ModelFetchResult:
    return ModelFetchResult(
        role=role,
        model_id=entry.model_id,
        status=status,
        weights_path=weights_path,
        sha256=sha256_file(weights_path) if weights_path is not None else None,
    )


_BUILTIN_VISION_DELIVERY: frozenset[tuple[str, str]] = frozenset(
    {
        ("vision_face_detector", "mediapipe-face-detector"),
        ("vision_face_detector", "yunet-face-detector"),
        ("vision_deepfake", "vit-deepfake-vs-real-baseline"),
        ("vision_manipulation", "dinov2-forensics-guard-tiny"),
    }
)
_AUTO_HF_BASE_ROLES: frozenset[str] = frozenset(
    {
        "verification_nli",
        "verification_nli_fast",
        "verification_reranker",
        "verification_embedder",
        "urdu_translator",
    }
)


def _resolve_role_hf_repo(role: str, override: str | None = None) -> str | None:
    specific = (os.getenv(f"{role.upper()}_HF_REPO") or "").strip()
    if specific:
        return specific
    if role == "nlp_credibility":
        legacy = (override or os.getenv("NLP_MODEL_HF_REPO") or "").strip()
        if legacy:
            return legacy
    return None


def build_release_preflight(
    registry_path: Path,
    *,
    include_vision: bool = True,
    hf_repo_id: str | None = None,
    weights_url: str | None = None,
) -> dict[str, Any]:
    """Audit registered models, commercial approvals, hashes, and cold-boot delivery sources."""
    registry = ModelRegistry.load(Path(registry_path))
    legacy_url = (weights_url or os.getenv("NLP_MODEL_WEIGHTS_URL") or "").strip() or None
    role_reports: dict[str, dict[str, Any]] = {}
    required_blockers: list[str] = []
    cold_boot_blockers: list[str] = []
    optional_warnings: list[str] = []

    all_roles = list(registry.models.keys())
    for req_role in REQUIRED_RELEASE_ROLES:
        if req_role not in registry.models:
            all_roles.append(req_role)

    for role in all_roles:
        if not include_vision and role.startswith("vision_"):
            continue
        is_required = role in REQUIRED_RELEASE_ROLES
        entry = registry.get(role)
        if entry is None:
            blocker = f"missing_required_role:{role}"
            required_blockers.append(blocker)
            cold_boot_blockers.append(blocker)
            role_reports[role] = {
                "registered": False,
                "required_for_release": is_required,
                "approved_for_release": False,
                "weights_present": False,
                "sha256_valid": False,
                "delivery_source": "none",
                "blockers": [blocker],
            }
            continue

        target_dir = registry.resolve_path(entry)
        weights_path = locate_weights_file(target_dir, runtime=entry.runtime)
        weights_present = weights_path is not None
        sha_valid = bool(
            weights_path is not None
            and entry.weights_sha256 is not None
            and sha256_file(weights_path) == entry.weights_sha256
        )

        role_url = (os.getenv(f"{role.upper()}_WEIGHTS_URL") or "").strip() or None
        role_hf_repo = _resolve_role_hf_repo(role, hf_repo_id)
        if role_url or (role == "nlp_credibility" and legacy_url):
            delivery_source = "env_weights_url"
        elif role_hf_repo:
            delivery_source = "env_hf_repo"
        elif (role, entry.model_id) in _BUILTIN_VISION_DELIVERY:
            delivery_source = "builtin_vision"
        elif role in _AUTO_HF_BASE_ROLES and entry.base_model:
            delivery_source = "upstream_base_model"
        elif sha_valid:
            delivery_source = "local_only"
        else:
            delivery_source = "none"

        blockers: list[str] = []
        if not entry.approved_for_release:
            blockers.append(f"unapproved_or_missing_license:{role}")
        if weights_present and entry.weights_sha256 and not sha_valid:
            blockers.append(f"sha256_mismatch:{role}")
        if not sha_valid and delivery_source in {"none", "local_only"}:
            blockers.append(f"missing_cold_start_delivery:{role}")

        if is_required:
            required_blockers.extend(blockers)
            if delivery_source in {"none", "local_only"}:
                cold_boot_blockers.append(f"unconfigured_remote_delivery:{role}")
        elif blockers:
            optional_warnings.extend(blockers)

        role_reports[role] = {
            "registered": True,
            "model_id": entry.model_id,
            "version": entry.version,
            "required_for_release": is_required,
            "commercial_use_approved": entry.commercial_use_approved,
            "approved_for_release": entry.approved_for_release,
            "license": entry.license,
            "weights_present": weights_present,
            "sha256_valid": sha_valid,
            "delivery_source": delivery_source,
            "blockers": blockers,
        }

    return {
        "registry_path": str(Path(registry_path).resolve()),
        "release_ready": len(required_blockers) == 0,
        "cold_boot_ready": len(cold_boot_blockers) == 0,
        "required_blockers": required_blockers,
        "cold_boot_blockers": cold_boot_blockers,
        "optional_warnings": optional_warnings,
        "roles": role_reports,
    }


def ensure_registered_models(
    registry_path: Path,
    *,
    hf_repo_id: str | None = None,
    hf_token: str | None = None,
    weights_url: str | None = None,
    strict: bool = False,
    include_vision: bool = True,
    force_redownload: bool = False,
    release: bool = False,
) -> list[ModelFetchResult]:
    """Verify and, if configured, download weights for registered models against registry.yaml.

    Existing weights files that fail SHA-256 verification raise ModelChecksumError immediately
    unless force_redownload=True is explicitly requested.
    """
    registry = ModelRegistry.load(Path(registry_path))
    if release:
        registry.require_release_models()
        registry = registry.approved_only()
    resolved_hf_token = (
        hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None
    resolved_url = (weights_url or os.getenv("NLP_MODEL_WEIGHTS_URL") or "").strip() or None

    results: list[ModelFetchResult] = []
    for role, entry in registry.models.items():
        if not include_vision and role.startswith("vision_"):
            continue
        target_dir = registry.resolve_path(entry)
        existing_weights = locate_weights_file(target_dir, runtime=entry.runtime)

        if existing_weights is not None and not force_redownload:
            verified_path = verify_entry_weights(registry, role)
            results.append(
                _record_fetch_result(role, entry, status="verified", weights_path=verified_path)
            )
            continue

        role_url = (os.getenv(f"{role.upper()}_WEIGHTS_URL") or "").strip()
        if role_url:
            if not entry.weights_sha256 or urlparse(role_url).scheme != "https":
                raise ModelDeliveryError(f"{role} delivery requires HTTPS and a registry SHA-256.")
            fetched_path = download_from_signed_url(entry, target_dir, role_url)
            results.append(
                _record_fetch_result(role, entry, status="downloaded", weights_path=fetched_path)
            )
            continue

        role_hf_repo = _resolve_role_hf_repo(role, hf_repo_id)
        if role_hf_repo is not None:
            fetched_path = download_from_hf_repo(
                entry,
                target_dir,
                role_hf_repo,
                hf_token=resolved_hf_token,
            )
            results.append(
                _record_fetch_result(role, entry, status="downloaded", weights_path=fetched_path)
            )
            continue

        if role.startswith("vision_") and _fetch_vision_role(role, entry, target_dir):
            verified_path = verify_entry_weights(registry, role)
            results.append(
                _record_fetch_result(role, entry, status="downloaded", weights_path=verified_path)
            )
            continue

        if role == "nlp_credibility" and resolved_url is not None:
            fetched_path = download_from_signed_url(entry, target_dir, resolved_url)
            results.append(
                _record_fetch_result(role, entry, status="downloaded", weights_path=fetched_path)
            )
            continue

        if role in _AUTO_HF_BASE_ROLES and entry.base_model:
            fetched_path = download_from_hf_repo(
                entry,
                target_dir,
                entry.base_model,
                hf_token=resolved_hf_token,
            )
            results.append(
                _record_fetch_result(role, entry, status="downloaded", weights_path=fetched_path)
            )
            continue

        message = (
            f"Weights missing for '{role}' ({entry.model_id}) at '{target_dir}'. "
            f"Configure {role.upper()}_WEIGHTS_URL or {role.upper()}_HF_REPO."
        )
        if strict:
            raise ModelDeliveryError(message)
        logger.warning(message)
        results.append(_record_fetch_result(role, entry, status="missing", weights_path=None))

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify sentilliQ model weights from registry.yaml."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path(os.getenv("MODEL_REGISTRY_PATH", "model_artifacts/registry.yaml")),
        help="Path to model_artifacts/registry.yaml.",
    )
    parser.add_argument(
        "--hf-repo",
        default=None,
        help="Hugging Face Hub repo ID for nlp_credibility (overrides NLP_MODEL_HF_REPO).",
    )
    parser.add_argument(
        "--weights-url",
        default=None,
        help="Signed HTTPS download URL for nlp_credibility (overrides NLP_MODEL_WEIGHTS_URL).",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        default=os.getenv("APP_ENV", "").strip().lower() in {"production", "staging"},
        help="Require reviewed core models and omit unapproved optional models.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit if any registered model weights are still missing.",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip downloading/verifying vision_* roles.",
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Re-download weights even if present locally.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Audit commercial approval, checksums, and cold-boot delivery without downloading.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output when running --preflight.",
    )
    return parser


def _resolve_cli_registry_path(raw_path: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() or candidate.exists():
        return candidate.resolve()
    repo_relative = Path(__file__).resolve().parents[2] / candidate
    if repo_relative.exists():
        return repo_relative.resolve()
    return candidate.resolve()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for fetching and verifying registered model weights."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    registry_path = _resolve_cli_registry_path(args.registry)
    if args.preflight:
        report = build_release_preflight(
            registry_path,
            include_vision=not args.skip_vision,
            hf_repo_id=args.hf_repo,
            weights_url=args.weights_url,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"Release ready: {report['release_ready']} "
                f"| Cold boot ready: {report['cold_boot_ready']}"
            )
            for role, info in report["roles"].items():
                print(
                    f"  - {role}: approved={info['approved_for_release']} "
                    f"sha_ok={info['sha256_valid']} delivery={info['delivery_source']} "
                    f"blockers={info['blockers']}"
                )
            if report["required_blockers"]:
                print(f"Required blockers: {report['required_blockers']}")
            if report["cold_boot_blockers"]:
                print(f"Cold-boot blockers: {report['cold_boot_blockers']}")
        return 1 if ((args.release or args.strict) and not report["release_ready"]) else 0

    try:
        outcomes = ensure_registered_models(
            registry_path,
            hf_repo_id=args.hf_repo,
            weights_url=args.weights_url,
            strict=args.strict or args.release,
            release=args.release,
            include_vision=not args.skip_vision,
            force_redownload=args.force_redownload,
        )
    except RegistryError as exc:
        logger.error("Model delivery/verification failed: %s", exc)
        return 1

    for outcome in outcomes:
        logger.info(
            "role=%s model_id=%s status=%s sha256=%s",
            outcome.role,
            outcome.model_id,
            outcome.status,
            outcome.sha256 or "none",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
