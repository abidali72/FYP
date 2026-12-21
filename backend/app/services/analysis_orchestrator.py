"""Central multimodal backend orchestrator connecting Vision, OCR, NLP, Geo, and Fusion."""

import asyncio
import inspect
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import AbstractContextManager
from pathlib import Path
from threading import Event
from typing import TypeVar
from uuid import UUID, uuid4

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ai.audio.transcription import AudioTranscriptionResult, is_predictive, transcribe_video_audio
from ai.nlp.inference.urdu_translator import UrduTranslatorProtocol, contains_urdu_script
from ai.nlp.preprocessing.text import count_alphabetic_tokens, normalize_text
from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    DatabaseError,
    InferenceExecutionError,
    InferenceTimeoutError,
    InvalidInputTypeError,
    NotFoundError,
    TextLengthValidationError,
    VideoDurationExceededAppError,
)
from app.core.logging import get_logger
from app.db.session import session_scope
from app.repositories import (
    AnalysisRepository,
    ExtractedLocationRepository,
    ModuleResultRepository,
    UploadedFileMetadataRepository,
)
from app.schemas.analysis import (
    AnalysisResponse,
    AnalysisResults,
    TextAnalysisCreateRequest,
    UrlAnalysisCreateRequest,
)
from app.schemas.errors import ErrorCode, ErrorDetail
from app.schemas.history import AnalysisHistory, AnalysisHistoryQuery
from app.services.cross_modal import compute_cross_modal_consistency
from app.services.media_staging import (
    cleanup_persisted_artifacts,
    compute_submission_sha256,
    persist_ela_artifact,
    sanitize_extension_for_mime,
    staged_media_workspace,
    verify_and_inspect_image_bytes,
    verify_video_magic_bytes,
)
from app.services.news_scraper import PublisherNewsScraper
from app.services.ocr_nlp_handoff import select_forwardable_ocr_text
from app.services.url_fetcher import UrlFetcherService, validate_and_normalize_url
from app.services.verification_service import (
    EvidenceVerificationService,
    build_verification_key_findings,
)
from app.utils.datetime import utc_now
from app.utils.uploads import (
    normalize_source_context,
    reject_null_bytes,
    sanitize_upload_filename,
)
from shared.constants import MAX_TEXT_CHARS, MIN_NLP_ALPHA_TOKENS, MIN_TEXT_CHARS
from shared.contracts.enums import (
    AnalysisStatus,
    InputType,
    ModalityName,
    ModuleStatus,
    PipelineStage,
)
from shared.contracts.fusion import FusionResult
from shared.contracts.geolocation import GeolocationResult
from shared.contracts.nlp import NamedEntity, NLPResult
from shared.contracts.ocr import OCRResult
from shared.contracts.verification import (
    ClaimBusterSourceResult,
    EvidenceVerificationResult,
    FactCheckSourceResult,
    NewsVerificationSourceResult,
    UrlExtractionSummary,
)
from shared.contracts.vision import VisionResult
from shared.exceptions import MediaValidationError
from shared.interfaces import (
    FusionServiceProtocol,
    GeolocationServiceProtocol,
    NLPServiceProtocol,
    OCRServiceProtocol,
    VideoFrameSamplerProtocol,
    VisionServiceProtocol,
)

_T = TypeVar("_T")
_PREDICTIVE_STATUSES = frozenset({ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE})
logger = get_logger(__name__)


class _AnalysisCancelledError(Exception):
    """Raised internally when the outer request deadline expires before completion."""


def _raise_if_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _AnalysisCancelledError()


def _make_failure_error(exc: Exception) -> ErrorDetail:
    if isinstance(exc, FuturesTimeoutError | TimeoutError):
        return ErrorDetail(
            code=ErrorCode.INFERENCE_TIMEOUT,
            message="Module execution exceeded configured timeout.",
            retryable=True,
        )
    return ErrorDetail(
        code=ErrorCode.INFERENCE_FAILURE,
        message=f"Module execution failed ({type(exc).__name__}).",
        retryable=True,
    )


def _run_with_timeout(
    fn: Callable[[], _T],
    *,
    timeout_seconds: float,
    on_failure: Callable[[Exception], _T],
) -> _T:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        result = future.result(timeout=timeout_seconds)
    except Exception as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        return on_failure(exc)
    executor.shutdown(wait=True)
    return result


def _await_future(
    future: Future[_T],
    *,
    timeout_seconds: float,
    on_failure: Callable[[Exception], _T],
) -> _T:
    try:
        return future.result(timeout=timeout_seconds)
    except Exception as exc:
        return on_failure(exc)


def _fallback_nlp(exc: Exception) -> NLPResult:
    return NLPResult(
        status=ModuleStatus.FAILURE,
        status_reason=f"NLP module failed: {type(exc).__name__}",
        error=_make_failure_error(exc),
        alphabetic_token_count=0,
        verdict=None,
    )


def _fallback_vision(exc: Exception, *, sampled_frames: int = 0) -> VisionResult:
    return VisionResult(
        status=ModuleStatus.FAILURE,
        status_reason=f"Vision module failed: {type(exc).__name__}",
        error=_make_failure_error(exc),
        sampled_frame_count=sampled_frames,
    )


def _fallback_ocr(exc: Exception, *, frames_sampled: int = 0) -> OCRResult:
    return OCRResult(
        status=ModuleStatus.FAILURE,
        status_reason=f"OCR module failed: {type(exc).__name__}",
        error=_make_failure_error(exc),
        frames_sampled=frames_sampled,
    )


def _fallback_audio(exc: Exception) -> AudioTranscriptionResult:
    return AudioTranscriptionResult(
        status=ModuleStatus.FAILURE,
        text=None,
        summary=f"Audio transcription failed: {type(exc).__name__}.",
    )


def _fallback_geo(exc: Exception) -> GeolocationResult:
    return GeolocationResult(
        status=ModuleStatus.FAILURE,
        status_reason=f"Geolocation module failed: {type(exc).__name__}",
        error=_make_failure_error(exc),
    )


def _fallback_verification(exc: Exception) -> EvidenceVerificationResult:
    reason = f"Verification check failed ({type(exc).__name__})."
    return EvidenceVerificationResult(
        status="partial",
        status_reason=reason,
        processing_ms=0,
        fact_check=FactCheckSourceResult(status="error", status_reason=reason),
        claimbuster=ClaimBusterSourceResult(status="error", status_reason=reason),
        news_coverage=NewsVerificationSourceResult(status="error", status_reason=reason),
    )


def _merge_verification_findings(
    fusion_res: FusionResult,
    verification: EvidenceVerificationResult,
) -> FusionResult:
    """Attach retrieved-evidence findings without changing the forensic assessment."""
    findings = list(build_verification_key_findings(verification))
    if fusion_res.overall_risk_score is not None:
        if verification.overall_verdict == "supported" and fusion_res.overall_risk_score >= 0.70:
            findings.append(
                "Cross-check note: stylistic/forensic indicators scored elevated risk while "
                "external evidence supported the claim; verify primary citations."
            )
        elif verification.overall_verdict == "refuted" and fusion_res.overall_risk_score < 0.40:
            findings.append(
                "Cross-check note: surface phrasing appeared formal, yet retrieved external "
                "sources contradict the factual claim."
            )
        elif verification.overall_verdict == "contested":
            findings.append(
                "Cross-check note: external sources disagree; treat factual claim as contested."
            )
    if not findings:
        return fusion_res
    merged = list(dict.fromkeys([*findings, *fusion_res.key_findings]))[:10]
    return fusion_res.model_copy(update={"key_findings": merged})


def _select_fusion_service(
    base_fusion: FusionServiceProtocol,
    *,
    vision: VisionResult | None,
) -> FusionServiceProtocol:
    """Prioritize visual forensics when strong AI-synthesis or deepfake cues are detected."""
    if vision is None or vision.status not in _PREDICTIVE_STATUSES:
        return base_fusion
    if not hasattr(base_fusion, "with_weights"):
        return base_fusion

    v_score = vision.visual_risk_score or 0.0
    d_score = (vision.deepfake.deepfake_score if vision.deepfake else None) or 0.0
    is_synth = bool(vision.manipulation and vision.manipulation.is_synthetic_suspected)

    if v_score >= 0.78 or d_score >= 0.78:
        return base_fusion.with_weights(nlp_weight=0.18, vision_weight=0.72, ocr_weight=0.10)
    if v_score >= 0.65 or d_score >= 0.65 or is_synth:
        return base_fusion.with_weights(nlp_weight=0.25, vision_weight=0.65, ocr_weight=0.10)
    return base_fusion


def _enrich_media_and_news_guidance(
    fusion_res: FusionResult,
    *,
    input_type: InputType,
    vision: VisionResult | None,
    nlp: NLPResult | None,
    verification: EvidenceVerificationResult,
) -> FusionResult:
    """Add plain-language media-vs-news guidance so users clearly spot fake media with news."""
    if vision is None or vision.status not in _PREDICTIVE_STATUSES:
        return fusion_res

    is_video = input_type == InputType.VIDEO
    media_noun = "video" if is_video else "image"
    v_score = vision.visual_risk_score or 0.0
    m_score = (vision.manipulation.manipulation_score if vision.manipulation else None) or 0.0
    d_score = (vision.deepfake.deepfake_score if vision.deepfake else None) or 0.0
    is_synth = bool(vision.manipulation and vision.manipulation.is_synthetic_suspected)
    ai_meta = bool(
        vision.exif and any("AI-generation or C2PA" in note for note in vision.exif.anomaly_notes)
    )

    if ai_meta:
        media_cue = (
            f"Explicit AI-generator or C2PA provenance metadata was found in this {media_noun}"
        )
        media_high = True
    elif d_score >= 0.65 and d_score >= m_score:
        media_cue = (
            f"Strong facial deepfake indicators ({round(d_score * 100)}%) "
            f"detected in this {media_noun}"
        )
        media_high = True
    elif m_score >= 0.65 or v_score >= 0.65 or is_synth:
        pct = round(max(v_score, m_score) * 100)
        media_cue = (
            f"Strong AI-generated or synthetic manipulation indicators ({pct}%) "
            f"detected in this {media_noun}"
        )
        media_high = True
    elif v_score >= 0.45:
        media_cue = (
            f"Moderate visual anomalies ({round(v_score * 100)}%) "
            f"detected in this {media_noun}; review frames/ELA"
        )
        media_high = False
    else:
        media_cue = (
            f"No strong visual AI-generation or deepfake artifacts ({round(v_score * 100)}%) "
            f"detected in this {media_noun}"
        )
        media_high = False

    has_nlp = (
        nlp is not None
        and nlp.status in _PREDICTIVE_STATUSES
        and nlp.credibility is not None
        and nlp.credibility.risk_score is not None
    )
    nlp_score = (
        nlp.credibility.risk_score
        if (
            nlp is not None
            and nlp.credibility is not None
            and nlp.credibility.risk_score is not None
        )
        else 0.0
    )
    verdict = verification.overall_verdict

    if verdict == "refuted":
        news_cue = "retrieved fact-check/news sources contradict or refute the accompanying claim"
    elif verdict == "contested":
        news_cue = "retrieved external sources disagree on the accompanying claim"
    elif verdict == "supported":
        news_cue = "retrieved external sources corroborate parts of the accompanying news claim"
    elif has_nlp and nlp_score >= 0.65:
        news_cue = (
            "accompanying news/caption wording shows elevated linguistic risk "
            f"({round(nlp_score * 100)}%)"
        )
    elif has_nlp:
        news_cue = (
            f"accompanying news/caption reads neutrally ({round(nlp_score * 100)}% text risk), "
            "but external verification is limited"
        )
    else:
        news_cue = "no accompanying news claim or caption text was analyzed"

    added_findings: list[str] = [f"Media authenticity check: {media_cue}."]
    if media_high:
        added_findings.append(
            f"Media + news guidance: {media_cue}, while {news_cue}. "
            f"Do not rely on this {media_noun} as authentic documentary proof — "
            "even if the paired text sounds credible."
        )
    elif verdict in {"refuted", "contested"} or (has_nlp and nlp_score >= 0.65):
        added_findings.append(
            f"Media + news guidance: {media_cue}, while {news_cue}. "
            f"Watch for real or unflagged visuals reused alongside misleading or unverified news."
        )

    merged = list(dict.fromkeys([*added_findings, *fusion_res.key_findings]))[:10]
    updated_summary = fusion_res.summary
    if fusion_res.status in _PREDICTIVE_STATUSES and media_high and updated_summary:
        updated_summary = f"{media_cue}; {news_cue}. " + updated_summary
    return fusion_res.model_copy(update={"key_findings": merged, "summary": updated_summary})


def _determine_analysis_status(
    *,
    nlp: NLPResult | None,
    vision: VisionResult | None,
    ocr: OCRResult | None,
    geo: GeolocationResult | None,
    fusion_status: ModuleStatus,
) -> AnalysisStatus:
    if fusion_status not in _PREDICTIVE_STATUSES:
        return AnalysisStatus.PARTIAL
    executed = [m for m in (nlp, vision, ocr, geo) if m is not None]
    for mod in executed:
        if mod.status in {ModuleStatus.FAILURE, ModuleStatus.UNAVAILABLE_MODEL}:
            return AnalysisStatus.PARTIAL
    return AnalysisStatus.COMPLETED


class AnalysisOrchestrator:
    """Central service coordinating validation, concurrent AI pipelines, Fusion, and DB."""

    def __init__(
        self,
        *,
        settings: Settings,
        nlp_service: NLPServiceProtocol,
        vision_service: VisionServiceProtocol,
        ocr_service: OCRServiceProtocol,
        geolocation_service: GeolocationServiceProtocol,
        fusion_service: FusionServiceProtocol,
        video_sampler: VideoFrameSamplerProtocol,
        url_fetcher: UrlFetcherService | None = None,
        verification_service: EvidenceVerificationService | None = None,
        session_provider: Callable[[], AbstractContextManager[Session]] | None = None,
        sentence_embedder: object | None = None,
        urdu_translator: UrduTranslatorProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._nlp = nlp_service
        self._vision = vision_service
        self._ocr = ocr_service
        self._geo = geolocation_service
        self._fusion = fusion_service
        self._video_sampler = video_sampler
        self._url_fetcher = url_fetcher or UrlFetcherService(
            timeout_seconds=settings.url_fetch_timeout_seconds,
            max_page_bytes=settings.max_url_page_bytes,
            max_image_bytes=settings.max_image_upload_bytes,
            max_images_to_inspect=settings.max_url_images_to_inspect,
            allow_private_targets=settings.allow_private_url_targets,
        )
        self._verification = verification_service or EvidenceVerificationService(
            timeout_seconds=settings.verification_timeout_seconds,
            low_memory_inference=settings.low_memory_inference,
            enable_google_fact_check=settings.enable_google_fact_check,
            google_fact_check_api_key=(
                settings.google_fact_check_api_key.get_secret_value()
                if settings.google_fact_check_api_key is not None
                else None
            ),
            enable_claimbuster=settings.enable_claimbuster,
            claimbuster_api_key=(
                settings.claimbuster_api_key.get_secret_value()
                if settings.claimbuster_api_key is not None
                else None
            ),
            enable_newsapi=settings.enable_newsapi,
            newsapi_api_key=(
                settings.newsapi_api_key.get_secret_value()
                if settings.newsapi_api_key is not None
                else None
            ),
            enable_wikipedia_rag=settings.verification_allow_live and settings.enable_wikipedia_rag,
            enable_open_news_rag=settings.verification_allow_live and settings.enable_open_news_rag,
            enable_adaptive_news=settings.verification_allow_live and settings.enable_open_news_rag,
            cache_ttl_seconds=settings.verification_cache_ttl_seconds,
            cache_max_entries=settings.verification_cache_max_entries,
            publisher_scraper=(
                PublisherNewsScraper(
                    timeout_seconds=settings.verification_timeout_seconds,
                    low_memory_inference=settings.low_memory_inference,
                )
                if settings.verification_allow_live and settings.enable_open_news_rag
                else None
            ),
        )
        self._session_provider = session_provider
        self._sentence_embedder = (
            sentence_embedder
            if sentence_embedder is not None
            else getattr(self._verification, "_sentence_embedder", None)
        )
        self._urdu_translator: UrduTranslatorProtocol | None = (
            urdu_translator
            if urdu_translator is not None
            else getattr(self._verification, "_urdu_translator", None)
        )

    def _translate_for_nlp_if_urdu(self, text: str | None) -> tuple[str | None, bool]:
        """Translate Urdu-script text to English for NLP/Geo while leaving non-Urdu unchanged."""
        if not text or not contains_urdu_script(text):
            return text, False
        translator = self._urdu_translator
        if translator is None or not translator.is_available():
            return text, False

        def _on_translation_failure(exc: Exception) -> list[str]:
            logger.warning(
                "Urdu-to-English translation skipped after error.",
                extra={"error_type": type(exc).__name__},
            )
            return []

        translated = _run_with_timeout(
            lambda: translator.translate_texts([text]),
            timeout_seconds=min(self._settings.module_timeout_seconds, 45.0),
            on_failure=_on_translation_failure,
        )
        if translated and translated[0].strip() and translated[0].strip() != text.strip():
            return translated[0].strip(), True
        return text, False

    def _run_verification_safely(
        self,
        *,
        text: str | None,
        title: str | None = None,
        entities: Sequence[NamedEntity] | None = None,
        source_url: str | None = None,
        skip_cache: bool = False,
        timeout_seconds: float | None = None,
    ) -> EvidenceVerificationResult:
        effective_timeout = (
            max(1.0, min(self._settings.verification_timeout_seconds, timeout_seconds))
            if timeout_seconds is not None
            else self._settings.verification_timeout_seconds
        )
        kwargs: dict[str, object] = {
            "text": text,
            "title": title,
            "entities": entities,
            "source_url": source_url,
            "skip_cache": skip_cache,
        }
        if isinstance(self._verification, EvidenceVerificationService):
            kwargs["timeout_seconds"] = effective_timeout
        return _run_with_timeout(
            lambda: self._verification.verify(**kwargs),  # type: ignore[arg-type]
            timeout_seconds=effective_timeout,
            on_failure=_fallback_verification,
        )

    def _run_geo_and_verification(
        self,
        *,
        entities: Sequence[NamedEntity] | None,
        geo_user_text: str | None,
        geo_ocr_text: str | None,
        exif_gps: object = None,
        verify_text: str | None,
        verify_title: str | None = None,
        source_url: str | None = None,
        skip_cache: bool = False,
        geo_timeout: float,
        verify_timeout: float,
    ) -> tuple[GeolocationResult, EvidenceVerificationResult]:
        """Run independent Geolocation and Evidence Verification stages concurrently."""
        stage_started = time.perf_counter()
        geo_deadline = stage_started + max(0.5, geo_timeout)
        verify_deadline = stage_started + max(0.5, verify_timeout)
        pool = ThreadPoolExecutor(max_workers=2)
        geo_future = pool.submit(
            self._geo.analyze,
            entities=entities,
            user_text=geo_user_text,
            ocr_text=geo_ocr_text,
            exif_gps=exif_gps,  # type: ignore[arg-type]
        )
        ver_kwargs: dict[str, object] = {
            "text": verify_text,
            "title": verify_title,
            "entities": entities,
            "source_url": source_url,
            "skip_cache": skip_cache,
        }
        if isinstance(self._verification, EvidenceVerificationService):
            ver_kwargs["timeout_seconds"] = max(1.0, verify_timeout)
        ver_future = pool.submit(self._verification.verify, **ver_kwargs)  # type: ignore[arg-type]
        try:
            geo_res = _await_future(
                geo_future,
                timeout_seconds=max(0.0, geo_deadline - time.perf_counter()),
                on_failure=_fallback_geo,
            )
            verification_res = _await_future(
                ver_future,
                timeout_seconds=max(0.0, verify_deadline - time.perf_counter()),
                on_failure=_fallback_verification,
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return geo_res, verification_res

    def _run_image_vision_and_ocr(
        self,
        *,
        analysis_id: UUID,
        file_bytes: bytes,
        declared_mime: str,
        input_type: InputType,
        media_dir: Path,
        mod_timeout: float,
        cancel_event: Event | None,
    ) -> tuple[VisionResult, OCRResult, str | None]:
        ela_storage_key: str | None = None
        with staged_media_workspace(
            file_bytes,
            mime_type=declared_mime,
            file_stem=str(analysis_id),
        ) as (staged_path, artifact_dir):
            stage_deadline = time.perf_counter() + mod_timeout
            pool = ThreadPoolExecutor(max_workers=2)
            vis_future = pool.submit(
                self._vision.analyze,
                staged_path,
                input_type=input_type,
                declared_mime_type=declared_mime,
                artifact_output_dir=artifact_dir,
                artifact_url_prefix=f"/media/ela/{analysis_id}",
            )
            ocr_kwargs: dict[str, object] = {
                "input_type": input_type,
                "declared_mime_type": declared_mime,
            }
            if "deadline" in inspect.signature(self._ocr.extract).parameters:
                ocr_kwargs["deadline"] = stage_deadline - 2.0
            ocr_future = pool.submit(
                self._ocr.extract,
                staged_path,
                **ocr_kwargs,  # type: ignore[arg-type]
            )
            try:
                vision_res = _await_future(
                    vis_future,
                    timeout_seconds=max(0.0, stage_deadline - time.perf_counter()),
                    on_failure=lambda exc: _fallback_vision(exc, sampled_frames=1),
                )
                ocr_res = _await_future(
                    ocr_future,
                    timeout_seconds=max(0.0, stage_deadline - time.perf_counter()),
                    on_failure=lambda exc: _fallback_ocr(exc, frames_sampled=1),
                )
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            _raise_if_cancelled(cancel_event)

            if vision_res.ela is not None and vision_res.ela.artifact_url:
                temp_ela_candidate = Path(vision_res.ela.artifact_url)
                if not temp_ela_candidate.is_file():
                    ela_matches = list(artifact_dir.glob("*_ela.png"))
                    temp_ela_candidate = ela_matches[0] if ela_matches else temp_ela_candidate
                ela_storage_key, ela_public_url = persist_ela_artifact(
                    temp_ela_candidate,
                    media_storage_dir=media_dir,
                    analysis_id=analysis_id,
                )
                if ela_public_url is not None:
                    updated_ela = vision_res.ela.model_copy(update={"artifact_url": ela_public_url})
                    vision_res = vision_res.model_copy(update={"ela": updated_ela})

        return vision_res, ocr_res, ela_storage_key

    def _open_session(self) -> AbstractContextManager[Session]:
        if self._session_provider is not None:
            return self._session_provider()
        return session_scope(self._settings)

    def _lookup_cached_response(
        self,
        *,
        content_sha256: str,
        input_type: InputType,
    ) -> AnalysisResponse | None:
        with self._open_session() as db:
            repo = AnalysisRepository(db)
            hit = repo.find_cached_by_sha256(content_sha256, input_type)
            if hit is None or not hit.report_payload:
                return None
            parsed = AnalysisResponse.model_validate(hit.report_payload)
            # A transient failure must not become the permanent result for this input.
            results = parsed.results
            if any(
                module is not None and module.status == ModuleStatus.FAILURE
                for module in (results.nlp, results.vision, results.ocr, results.geolocation)
            ):
                return None
            verification = results.verification
            if (
                verification is not None
                and all(
                    source.status == "error"
                    for source in (
                        verification.news_coverage,
                        verification.fact_check,
                        verification.claimbuster,
                    )
                )
                and not verification.evidence_passages
            ):
                return None
            return parsed.model_copy(update={"cached": True})

    def _persist_module_result(
        self,
        repo: ModuleResultRepository,
        *,
        analysis_id: UUID,
        module_name: ModalityName,
        result: NLPResult | VisionResult | OCRResult | GeolocationResult,
        risk_score: float | None = None,
    ) -> None:
        is_predictive = result.status in _PREDICTIVE_STATUSES
        meta = result.model_meta
        repo.upsert(
            analysis_id=analysis_id,
            module_name=module_name,
            status=result.status,
            status_reason=result.status_reason,
            risk_score=risk_score if is_predictive else None,
            confidence=result.confidence if is_predictive else None,
            confidence_level=result.confidence_level if is_predictive else None,
            model_id=meta.model_id if meta is not None else None,
            model_version=meta.model_version if meta is not None else None,
            runtime=meta.runtime if meta is not None else None,
            processing_ms=result.processing_ms,
            result_payload=result.model_dump(mode="json"),
            warnings=list(result.warnings),
            error_code=result.error.code if result.error is not None else None,
            error_message=result.error.message if result.error is not None else None,
        )

    def _mark_failed_safe(
        self,
        analysis_id: UUID | None,
        *,
        error_code: ErrorCode,
        message: str,
        retryable: bool,
        elapsed_ms: int,
    ) -> None:
        if analysis_id is None:
            return
        try:
            err_detail = ErrorDetail(code=error_code, message=message[:1000], retryable=retryable)
            with self._open_session() as db:
                AnalysisRepository(db).mark_failed(
                    analysis_id,
                    error_code=error_code,
                    error_message=message,
                    error_payload=err_detail.model_dump(mode="json"),
                    processing_ms=elapsed_ms,
                )
        except Exception:
            pass

    def _raise_if_total_inference_failure(
        self,
        *,
        analysis_id: UUID,
        input_type: InputType,
        started: float,
        nlp_res: NLPResult,
        fusion_overall_risk_score: float | None,
        vision_res: VisionResult | None = None,
    ) -> None:
        if fusion_overall_risk_score is not None:
            return

        if input_type == InputType.TEXT:
            failed_modules: list[tuple[str, ErrorDetail | None]] = (
                [("NLP", nlp_res.error)] if nlp_res.status == ModuleStatus.FAILURE else []
            )
        elif input_type == InputType.URL:
            vision_unscored = vision_res is None or vision_res.status in {
                ModuleStatus.FAILURE,
                ModuleStatus.MISSING_RESULTS,
                ModuleStatus.UNAVAILABLE_MODEL,
            }
            if nlp_res.status == ModuleStatus.FAILURE and vision_unscored:
                failed_modules = [("NLP", nlp_res.error)]
                if vision_res is not None and vision_res.status == ModuleStatus.FAILURE:
                    failed_modules.insert(0, ("Vision", vision_res.error))
            else:
                failed_modules = []
        else:
            failed_modules = (
                [("Vision", vision_res.error), ("NLP", nlp_res.error)]
                if (
                    vision_res is not None
                    and vision_res.status == ModuleStatus.FAILURE
                    and nlp_res.status == ModuleStatus.FAILURE
                )
                else []
            )

        if not failed_modules:
            return

        timed_out = any(
            err is not None and err.code == ErrorCode.INFERENCE_TIMEOUT for _, err in failed_modules
        )
        details = "; ".join(
            f"{name}: {err.message}" if err is not None and err.message else f"{name}: failed"
            for name, err in failed_modules
        )
        message = f"Analysis failed because inference could not produce a verdict ({details})."
        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        err_code = ErrorCode.INFERENCE_TIMEOUT if timed_out else ErrorCode.INFERENCE_FAILURE
        self._mark_failed_safe(
            analysis_id,
            error_code=err_code,
            message=message,
            retryable=True,
            elapsed_ms=elapsed_ms,
        )
        if timed_out:
            raise InferenceTimeoutError(message=message, analysis_id=analysis_id)
        raise InferenceExecutionError(message=message, analysis_id=analysis_id)

    def _execute_text_sync(
        self,
        request: TextAnalysisCreateRequest,
        *,
        tracked_id: list[UUID],
        cancel_event: Event | None = None,
    ) -> AnalysisResponse:
        started = time.perf_counter()
        if request.input_type != InputType.TEXT:
            raise InvalidInputTypeError(
                message=f"Expected input_type 'text', received '{request.input_type.value}'."
            )

        reject_null_bytes(request.text, field_name="text")
        cleaned_source_context = normalize_source_context(request.source_context)
        cleaned_text = request.text.strip()
        if not cleaned_text:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_SHORT,
                message="Enter article or claim text to analyze (empty input is not accepted).",
            )
        if len(cleaned_text) > MAX_TEXT_CHARS:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_LONG,
                message=(
                    f"Submitted text has {len(cleaned_text)} characters; maximum is "
                    f"{MAX_TEXT_CHARS}."
                ),
            )
        text_without_urls = normalize_text(cleaned_text)
        alpha_tokens = count_alphabetic_tokens(text_without_urls)
        if not text_without_urls and alpha_tokens == 0:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_SHORT,
                message=(
                    "Link-only submissions are not supported for text analysis. "
                    "Paste at least 15 alphabetic words of article or claim text, "
                    "or use URL analysis."
                ),
            )
        if len(cleaned_text) < MIN_TEXT_CHARS:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_SHORT,
                message=(
                    f"Submitted text has {len(cleaned_text)} characters; minimum is "
                    f"{MIN_TEXT_CHARS} characters and {MIN_NLP_ALPHA_TOKENS} alphabetic words."
                ),
            )
        if alpha_tokens < MIN_NLP_ALPHA_TOKENS:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_SHORT,
                message=(
                    f"Submitted text has {alpha_tokens} alphabetic words; minimum is "
                    f"{MIN_NLP_ALPHA_TOKENS} words."
                ),
            )

        content_sha256 = compute_submission_sha256(
            input_type=InputType.TEXT,
            text=cleaned_text,
        )
        if not request.skip_cache:
            cached_resp = self._lookup_cached_response(
                content_sha256=content_sha256,
                input_type=InputType.TEXT,
            )
            if cached_resp is not None:
                return cached_resp

        analysis_id = uuid4()
        tracked_id.append(analysis_id)
        snippet = cleaned_text[:300]

        with self._open_session() as db:
            repo = AnalysisRepository(db)
            created_row = repo.create(
                analysis_id=analysis_id,
                input_type=InputType.TEXT,
                input_text=cleaned_text,
                source_context=cleaned_source_context,
                title_or_snippet=snippet,
                content_sha256=content_sha256,
            )
            created_at = created_row.created_at
            repo.update_stage(
                analysis_id,
                status=AnalysisStatus.PROCESSING,
                stage=PipelineStage.PROCESSING_NLP_GEO,
                progress_percent=30,
            )

        mod_timeout = self._settings.module_timeout_seconds
        req_deadline = started + self._settings.text_analysis_timeout_seconds
        _raise_if_cancelled(cancel_event)
        nlp_input_text, was_urdu_translated = self._translate_for_nlp_if_urdu(cleaned_text)
        nlp_res = _run_with_timeout(
            lambda: self._nlp.analyze(user_text=nlp_input_text, ocr_text=None),
            timeout_seconds=min(mod_timeout, 25.0),
            on_failure=_fallback_nlp,
        )
        if was_urdu_translated and "translated_urdu_input_for_nlp" not in nlp_res.warnings:
            nlp_res = nlp_res.model_copy(
                update={"warnings": [*nlp_res.warnings, "translated_urdu_input_for_nlp"]}
            )
        _raise_if_cancelled(cancel_event)
        passed_entities = nlp_res.entities if nlp_res.sub_models else None
        remaining_budget = max(1.0, req_deadline - time.perf_counter() - 2.0)
        geo_res, verification_res = self._run_geo_and_verification(
            entities=passed_entities,
            geo_user_text=nlp_input_text,
            geo_ocr_text=None,
            exif_gps=None,
            verify_text=nlp_input_text if was_urdu_translated else cleaned_text,
            skip_cache=request.skip_cache,
            geo_timeout=min(mod_timeout, 12.0, remaining_budget),
            verify_timeout=min(self._settings.verification_timeout_seconds, remaining_budget),
        )
        _raise_if_cancelled(cancel_event)

        fusion_res = self._fusion.fuse(
            nlp=nlp_res,
            vision=None,
            ocr=None,
            geolocation=geo_res,
            ocr_text_analyzed_by_nlp=False,
        )
        fusion_res = _merge_verification_findings(fusion_res, verification_res)
        _raise_if_cancelled(cancel_event)
        self._raise_if_total_inference_failure(
            analysis_id=analysis_id,
            input_type=InputType.TEXT,
            started=started,
            nlp_res=nlp_res,
            fusion_overall_risk_score=fusion_res.overall_risk_score,
        )
        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        completed_at = max(utc_now(), created_at)
        final_status = _determine_analysis_status(
            nlp=nlp_res,
            vision=None,
            ocr=None,
            geo=geo_res,
            fusion_status=fusion_res.status,
        )

        response = AnalysisResponse(
            analysis_id=analysis_id,
            input_type=InputType.TEXT,
            status=final_status,
            results=AnalysisResults(
                nlp=nlp_res,
                vision=None,
                ocr=None,
                geolocation=geo_res,
                verification=verification_res,
            ),
            final_result=fusion_res,
            created_at=created_at,
            completed_at=completed_at,
            processing_ms=elapsed_ms,
            cached=False,
            content_sha256=content_sha256,
            error=None,
        )

        with self._open_session() as db:
            _raise_if_cancelled(cancel_event)
            mod_repo = ModuleResultRepository(db)
            nlp_risk = nlp_res.credibility.risk_score if nlp_res.credibility is not None else None
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.NLP,
                result=nlp_res,
                risk_score=nlp_risk,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.GEOLOCATION,
                result=geo_res,
            )
            ExtractedLocationRepository(db).replace_for_analysis(analysis_id, geo_res.locations)
            AnalysisRepository(db).mark_completed(
                analysis_id,
                status=final_status,
                overall_risk_score=fusion_res.overall_risk_score,
                risk_tier=fusion_res.risk_tier,
                confidence=fusion_res.confidence,
                confidence_level=fusion_res.confidence_level,
                fusion_payload=fusion_res.model_dump(mode="json"),
                report_payload=response.model_dump(mode="json"),
                processing_ms=elapsed_ms,
                completed_at=completed_at,
            )

        return response

    def _execute_image_sync(
        self,
        *,
        file_bytes: bytes,
        original_filename: str,
        declared_mime: str,
        input_type: InputType,
        text: str | None,
        source_context: str | None,
        skip_cache: bool,
        tracked_id: list[UUID],
        cancel_event: Event | None = None,
    ) -> AnalysisResponse:
        started = time.perf_counter()
        if input_type not in {InputType.IMAGE, InputType.MEME, InputType.SCREENSHOT}:
            raise InvalidInputTypeError(
                message=(
                    f"Image endpoint expects 'image', 'meme', or 'screenshot', "
                    f"got '{input_type.value}'."
                )
            )

        reject_null_bytes(text, field_name="text")
        cleaned_source_context = normalize_source_context(source_context)
        safe_filename = sanitize_upload_filename(
            original_filename,
            default_stem="image",
            mime_type=declared_mime,
        )
        cleaned_caption = text.strip() if text else None
        if cleaned_caption == "":
            cleaned_caption = None
        if cleaned_caption and len(cleaned_caption) > MAX_TEXT_CHARS:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_LONG,
                message=(
                    f"Caption text has {len(cleaned_caption)} characters; maximum is "
                    f"{MAX_TEXT_CHARS}."
                ),
            )

        width, height = verify_and_inspect_image_bytes(
            file_bytes,
            declared_mime=declared_mime,
            max_bytes=self._settings.max_image_upload_bytes,
        )
        content_sha256 = compute_submission_sha256(
            input_type=input_type,
            text=cleaned_caption,
            media_bytes=file_bytes,
        )
        if not skip_cache:
            cached_resp = self._lookup_cached_response(
                content_sha256=content_sha256,
                input_type=input_type,
            )
            if cached_resp is not None:
                return cached_resp

        analysis_id = uuid4()
        tracked_id.append(analysis_id)
        snippet = (cleaned_caption or safe_filename)[:300]
        media_dir = self._settings.resolve_repo_path(self._settings.media_storage_dir)
        ext = sanitize_extension_for_mime(declared_mime)

        with self._open_session() as db:
            repo = AnalysisRepository(db)
            created_row = repo.create(
                analysis_id=analysis_id,
                input_type=input_type,
                input_text=cleaned_caption,
                source_context=cleaned_source_context,
                title_or_snippet=snippet,
                content_sha256=content_sha256,
            )
            created_at = created_row.created_at
            UploadedFileMetadataRepository(db).create(
                analysis_id=analysis_id,
                original_filename=safe_filename[:255],
                storage_key=f"uploads/{analysis_id}{ext}",
                mime_type=declared_mime,
                size_bytes=len(file_bytes),
                sha256=content_sha256,
                width=width,
                height=height,
            )
            repo.update_stage(
                analysis_id,
                status=AnalysisStatus.PROCESSING,
                stage=PipelineStage.PROCESSING_CV_OCR,
                progress_percent=25,
            )

        mod_timeout = self._settings.module_timeout_seconds
        vision_res, ocr_res, ela_storage_key = self._run_image_vision_and_ocr(
            analysis_id=analysis_id,
            file_bytes=file_bytes,
            declared_mime=declared_mime,
            input_type=input_type,
            media_dir=media_dir,
            mod_timeout=mod_timeout,
            cancel_event=cancel_event,
        )

        _raise_if_cancelled(cancel_event)
        with self._open_session() as db:
            if ela_storage_key is not None:
                UploadedFileMetadataRepository(db).update_ela_storage_key(
                    analysis_id,
                    ela_storage_key,
                )
            AnalysisRepository(db).update_stage(
                analysis_id,
                status=AnalysisStatus.PROCESSING,
                stage=PipelineStage.PROCESSING_NLP_GEO,
                progress_percent=65,
            )

        forwarded_ocr = select_forwardable_ocr_text(ocr_res)
        nlp_user_text, caption_was_urdu = self._translate_for_nlp_if_urdu(cleaned_caption)
        nlp_ocr_text, ocr_was_urdu = self._translate_for_nlp_if_urdu(forwarded_ocr)
        _raise_if_cancelled(cancel_event)
        nlp_res = _run_with_timeout(
            lambda: self._nlp.analyze(user_text=nlp_user_text, ocr_text=nlp_ocr_text),
            timeout_seconds=mod_timeout,
            on_failure=_fallback_nlp,
        )
        if (caption_was_urdu or ocr_was_urdu) and (
            "translated_urdu_input_for_nlp" not in nlp_res.warnings
        ):
            nlp_res = nlp_res.model_copy(
                update={"warnings": [*nlp_res.warnings, "translated_urdu_input_for_nlp"]}
            )
        _raise_if_cancelled(cancel_event)
        ocr_in_nlp = bool(forwarded_ocr and nlp_res.status in _PREDICTIVE_STATUSES)
        exif_gps = vision_res.exif.gps if (vision_res.exif and vision_res.exif.gps) else None
        passed_entities = nlp_res.entities if nlp_res.sub_models else None
        combined_text = " ".join(p for p in (nlp_user_text, nlp_ocr_text) if p).strip() or None
        remaining_budget = max(
            1.0, started + self._settings.image_analysis_timeout_seconds - time.perf_counter() - 2.0
        )
        geo_res, verification_res = self._run_geo_and_verification(
            entities=passed_entities,
            geo_user_text=nlp_user_text,
            geo_ocr_text=nlp_ocr_text,
            exif_gps=exif_gps,
            verify_text=combined_text,
            skip_cache=skip_cache,
            geo_timeout=min(mod_timeout, 12.0, remaining_budget),
            verify_timeout=min(self._settings.verification_timeout_seconds, remaining_budget),
        )
        _raise_if_cancelled(cancel_event)

        cross_modal_res = compute_cross_modal_consistency(
            primary_text=cleaned_caption,
            ocr_res=ocr_res,
            sentence_embedder=self._sentence_embedder,
        )
        fusion_service = _select_fusion_service(self._fusion, vision=vision_res)
        fusion_res = fusion_service.fuse(
            nlp=nlp_res,
            vision=vision_res,
            ocr=ocr_res,
            geolocation=geo_res,
            cross_modal=cross_modal_res,
            ocr_text_analyzed_by_nlp=ocr_in_nlp,
        )
        fusion_res = _merge_verification_findings(fusion_res, verification_res)
        fusion_res = _enrich_media_and_news_guidance(
            fusion_res,
            input_type=input_type,
            vision=vision_res,
            nlp=nlp_res,
            verification=verification_res,
        )
        _raise_if_cancelled(cancel_event)
        self._raise_if_total_inference_failure(
            analysis_id=analysis_id,
            input_type=input_type,
            started=started,
            nlp_res=nlp_res,
            vision_res=vision_res,
            fusion_overall_risk_score=fusion_res.overall_risk_score,
        )
        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        completed_at = max(utc_now(), created_at)
        final_status = _determine_analysis_status(
            nlp=nlp_res,
            vision=vision_res,
            ocr=ocr_res,
            geo=geo_res,
            fusion_status=fusion_res.status,
        )

        response = AnalysisResponse(
            analysis_id=analysis_id,
            input_type=input_type,
            status=final_status,
            results=AnalysisResults(
                nlp=nlp_res,
                vision=vision_res,
                ocr=ocr_res,
                geolocation=geo_res,
                verification=verification_res,
            ),
            final_result=fusion_res,
            created_at=created_at,
            completed_at=completed_at,
            processing_ms=elapsed_ms,
            cached=False,
            content_sha256=content_sha256,
            error=None,
        )

        with self._open_session() as db:
            _raise_if_cancelled(cancel_event)
            mod_repo = ModuleResultRepository(db)
            nlp_risk = nlp_res.credibility.risk_score if nlp_res.credibility is not None else None
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.VISION,
                result=vision_res,
                risk_score=vision_res.visual_risk_score,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.OCR,
                result=ocr_res,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.NLP,
                result=nlp_res,
                risk_score=nlp_risk,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.GEOLOCATION,
                result=geo_res,
            )
            ExtractedLocationRepository(db).replace_for_analysis(analysis_id, geo_res.locations)
            AnalysisRepository(db).mark_completed(
                analysis_id,
                status=final_status,
                overall_risk_score=fusion_res.overall_risk_score,
                risk_tier=fusion_res.risk_tier,
                confidence=fusion_res.confidence,
                confidence_level=fusion_res.confidence_level,
                fusion_payload=fusion_res.model_dump(mode="json"),
                report_payload=response.model_dump(mode="json"),
                processing_ms=elapsed_ms,
                completed_at=completed_at,
            )

        return response

    def _map_video_sampling_error(self, exc: MediaValidationError) -> AppError:
        code = getattr(exc, "error_code", ErrorCode.VALIDATION_ERROR)
        if code == ErrorCode.VIDEO_DURATION_EXCEEDED:
            return VideoDurationExceededAppError(message=str(exc))
        if code == ErrorCode.PAYLOAD_TOO_LARGE:
            return AppError(
                error_code=ErrorCode.PAYLOAD_TOO_LARGE,
                status_code=413,
                message=str(exc),
                retryable=False,
            )
        if code == ErrorCode.UNSUPPORTED_MEDIA_TYPE:
            return AppError(
                error_code=ErrorCode.UNSUPPORTED_MEDIA_TYPE,
                status_code=415,
                message=str(exc),
                retryable=False,
            )
        if code == ErrorCode.MEDIA_SIGNATURE_MISMATCH:
            return AppError(
                error_code=ErrorCode.MEDIA_SIGNATURE_MISMATCH,
                status_code=422,
                message=str(exc),
                retryable=False,
            )
        return AppError(
            error_code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message=str(exc) or "Invalid or corrupt video file.",
            retryable=False,
        )

    def _execute_video_sync(
        self,
        *,
        file_bytes: bytes,
        original_filename: str,
        declared_mime: str,
        text: str | None,
        source_context: str | None,
        skip_cache: bool,
        tracked_id: list[UUID],
        cancel_event: Event | None = None,
    ) -> AnalysisResponse:
        started = time.perf_counter()
        reject_null_bytes(text, field_name="text")
        cleaned_source_context = normalize_source_context(source_context)
        safe_filename = sanitize_upload_filename(
            original_filename,
            default_stem="video",
            mime_type=declared_mime,
        )
        cleaned_caption = text.strip() if text else None
        if cleaned_caption == "":
            cleaned_caption = None
        if cleaned_caption and len(cleaned_caption) > MAX_TEXT_CHARS:
            raise TextLengthValidationError(
                error_code=ErrorCode.TEXT_TOO_LONG,
                message=(
                    f"Caption text has {len(cleaned_caption)} characters; maximum is "
                    f"{MAX_TEXT_CHARS}."
                ),
            )

        verify_video_magic_bytes(
            file_bytes,
            declared_mime=declared_mime,
            max_bytes=self._settings.max_video_upload_bytes,
        )
        content_sha256 = compute_submission_sha256(
            input_type=InputType.VIDEO,
            text=cleaned_caption,
            media_bytes=file_bytes,
        )
        if not skip_cache:
            cached_resp = self._lookup_cached_response(
                content_sha256=content_sha256,
                input_type=InputType.VIDEO,
            )
            if cached_resp is not None:
                return cached_resp

        analysis_id = uuid4()
        mod_timeout = self._settings.module_timeout_seconds
        ext = sanitize_extension_for_mime(declared_mime)

        with staged_media_workspace(
            file_bytes,
            mime_type=declared_mime,
            file_stem=str(analysis_id),
        ) as (staged_path, artifact_dir):
            try:
                bundle = self._video_sampler.sample(
                    staged_path,
                    declared_mime_type=declared_mime,
                    max_duration_seconds=float(self._settings.max_video_duration_seconds),
                )
            except MediaValidationError as exc:
                raise self._map_video_sampling_error(exc) from exc

            tracked_id.append(analysis_id)
            snippet = (cleaned_caption or safe_filename)[:300]

            with self._open_session() as db:
                repo = AnalysisRepository(db)
                created_row = repo.create(
                    analysis_id=analysis_id,
                    input_type=InputType.VIDEO,
                    input_text=cleaned_caption,
                    source_context=cleaned_source_context,
                    title_or_snippet=snippet,
                    content_sha256=content_sha256,
                )
                created_at = created_row.created_at
                UploadedFileMetadataRepository(db).create(
                    analysis_id=analysis_id,
                    original_filename=safe_filename[:255],
                    storage_key=f"uploads/{analysis_id}{ext}",
                    mime_type=declared_mime,
                    size_bytes=len(file_bytes),
                    sha256=content_sha256,
                    width=bundle.width,
                    height=bundle.height,
                    duration_seconds=bundle.duration_seconds,
                )
                repo.update_stage(
                    analysis_id,
                    status=AnalysisStatus.PROCESSING,
                    stage=PipelineStage.PROCESSING_CV_OCR,
                    progress_percent=30,
                )

            frame_count = len(bundle.frames)
            media_dir = self._settings.resolve_repo_path(self._settings.media_storage_dir)
            frames_dir = media_dir / "frames" / str(analysis_id)
            frames_url_prefix = f"/media/frames/{analysis_id}"
            stage_deadline = time.perf_counter() + mod_timeout
            pool = ThreadPoolExecutor(max_workers=3)
            vis_future = pool.submit(
                self._vision.analyze,
                staged_path,
                input_type=InputType.VIDEO,
                declared_mime_type=declared_mime,
                shared_frames=bundle.frames,
                artifact_output_dir=frames_dir,
                artifact_url_prefix=frames_url_prefix,
            )
            vid_ocr_kwargs: dict[str, object] = {
                "input_type": InputType.VIDEO,
                "declared_mime_type": declared_mime,
                "shared_frames": bundle.frames,
            }
            if "deadline" in inspect.signature(self._ocr.extract).parameters:
                vid_ocr_kwargs["deadline"] = stage_deadline - 2.0
            ocr_future = pool.submit(
                self._ocr.extract,
                staged_path,
                **vid_ocr_kwargs,  # type: ignore[arg-type]
            )
            audio_future = pool.submit(
                transcribe_video_audio,
                staged_path,
                enabled=self._settings.audio_transcription_enabled,
                model_size=self._settings.audio_transcription_model,
                download_root=self._settings.audio_transcription_download_root,
                timeout_seconds=self._settings.audio_transcription_timeout_seconds,
            )
            try:
                vision_res = _await_future(
                    vis_future,
                    timeout_seconds=max(0.0, stage_deadline - time.perf_counter()),
                    on_failure=lambda exc: _fallback_vision(exc, sampled_frames=frame_count),
                )
                ocr_res = _await_future(
                    ocr_future,
                    timeout_seconds=max(0.0, stage_deadline - time.perf_counter()),
                    on_failure=lambda exc: _fallback_ocr(exc, frames_sampled=frame_count),
                )
                audio_res = _await_future(
                    audio_future,
                    timeout_seconds=max(0.0, stage_deadline - time.perf_counter()),
                    on_failure=_fallback_audio,
                )
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        _raise_if_cancelled(cancel_event)
        with self._open_session() as db:
            AnalysisRepository(db).update_stage(
                analysis_id,
                status=AnalysisStatus.PROCESSING,
                stage=PipelineStage.PROCESSING_NLP_GEO,
                progress_percent=65,
            )

        forwarded_ocr = select_forwardable_ocr_text(ocr_res)
        transcript = audio_res.text if is_predictive(audio_res) else None
        if transcript:
            logger.info(
                "Video audio transcript forwarded to NLP.",
                extra={
                    "analysis_id": str(analysis_id),
                    "transcript_chars": len(transcript),
                    "audio_status": audio_res.status.value,
                },
            )
        media_text = " ".join(p for p in (forwarded_ocr, transcript) if p).strip() or None
        nlp_user_text, caption_was_urdu = self._translate_for_nlp_if_urdu(cleaned_caption)
        nlp_media_text, media_was_urdu = self._translate_for_nlp_if_urdu(media_text)
        _raise_if_cancelled(cancel_event)
        nlp_res = _run_with_timeout(
            lambda: self._nlp.analyze(user_text=nlp_user_text, ocr_text=nlp_media_text),
            timeout_seconds=mod_timeout,
            on_failure=_fallback_nlp,
        )
        if (caption_was_urdu or media_was_urdu) and (
            "translated_urdu_input_for_nlp" not in nlp_res.warnings
        ):
            nlp_res = nlp_res.model_copy(
                update={"warnings": [*nlp_res.warnings, "translated_urdu_input_for_nlp"]}
            )
        _raise_if_cancelled(cancel_event)
        ocr_in_nlp = bool(forwarded_ocr and nlp_res.status in _PREDICTIVE_STATUSES)
        passed_entities = nlp_res.entities if nlp_res.sub_models else None
        combined_text = " ".join(p for p in (nlp_user_text, nlp_media_text) if p).strip() or None
        remaining_budget = max(
            1.0, started + self._settings.video_analysis_timeout_seconds - time.perf_counter() - 2.0
        )
        geo_res, verification_res = self._run_geo_and_verification(
            entities=passed_entities,
            geo_user_text=nlp_user_text,
            geo_ocr_text=nlp_media_text,
            exif_gps=None,
            verify_text=combined_text,
            skip_cache=skip_cache,
            geo_timeout=min(mod_timeout, 12.0, remaining_budget),
            verify_timeout=min(self._settings.verification_timeout_seconds, remaining_budget),
        )
        _raise_if_cancelled(cancel_event)

        cross_modal_res = compute_cross_modal_consistency(
            primary_text=cleaned_caption,
            ocr_res=ocr_res,
            sentence_embedder=self._sentence_embedder,
        )
        fusion_service = _select_fusion_service(self._fusion, vision=vision_res)
        fusion_res = fusion_service.fuse(
            nlp=nlp_res,
            vision=vision_res,
            ocr=ocr_res,
            geolocation=geo_res,
            cross_modal=cross_modal_res,
            ocr_text_analyzed_by_nlp=ocr_in_nlp,
        )
        fusion_res = _merge_verification_findings(fusion_res, verification_res)
        fusion_res = _enrich_media_and_news_guidance(
            fusion_res,
            input_type=InputType.VIDEO,
            vision=vision_res,
            nlp=nlp_res,
            verification=verification_res,
        )
        _raise_if_cancelled(cancel_event)
        self._raise_if_total_inference_failure(
            analysis_id=analysis_id,
            input_type=InputType.VIDEO,
            started=started,
            nlp_res=nlp_res,
            vision_res=vision_res,
            fusion_overall_risk_score=fusion_res.overall_risk_score,
        )
        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        completed_at = max(utc_now(), created_at)
        final_status = _determine_analysis_status(
            nlp=nlp_res,
            vision=vision_res,
            ocr=ocr_res,
            geo=geo_res,
            fusion_status=fusion_res.status,
        )

        response = AnalysisResponse(
            analysis_id=analysis_id,
            input_type=InputType.VIDEO,
            status=final_status,
            results=AnalysisResults(
                nlp=nlp_res,
                vision=vision_res,
                ocr=ocr_res,
                geolocation=geo_res,
                verification=verification_res,
            ),
            final_result=fusion_res,
            created_at=created_at,
            completed_at=completed_at,
            processing_ms=elapsed_ms,
            cached=False,
            content_sha256=content_sha256,
            error=None,
        )

        with self._open_session() as db:
            _raise_if_cancelled(cancel_event)
            mod_repo = ModuleResultRepository(db)
            nlp_risk = nlp_res.credibility.risk_score if nlp_res.credibility is not None else None
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.VISION,
                result=vision_res,
                risk_score=vision_res.visual_risk_score,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.OCR,
                result=ocr_res,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.NLP,
                result=nlp_res,
                risk_score=nlp_risk,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.GEOLOCATION,
                result=geo_res,
            )
            ExtractedLocationRepository(db).replace_for_analysis(analysis_id, geo_res.locations)
            AnalysisRepository(db).mark_completed(
                analysis_id,
                status=final_status,
                overall_risk_score=fusion_res.overall_risk_score,
                risk_tier=fusion_res.risk_tier,
                confidence=fusion_res.confidence,
                confidence_level=fusion_res.confidence_level,
                fusion_payload=fusion_res.model_dump(mode="json"),
                report_payload=response.model_dump(mode="json"),
                processing_ms=elapsed_ms,
                completed_at=completed_at,
            )

        return response

    def _log_analysis_summary(self, response: AnalysisResponse) -> None:
        """Record sanitized analysis metrics without logging user text or media."""
        final = response.final_result
        verdict = final.assessment_label if final is not None else response.status.value
        confidence = final.confidence if final is not None else None
        logger.info(
            "Analysis completed",
            extra={
                "analysis_id": str(response.analysis_id),
                "input_type": response.input_type.value,
                "status": response.status.value,
                "verdict": verdict,
                "confidence": confidence,
                "latency_ms": response.processing_ms,
                "cached": response.cached,
            },
        )

    async def _execute_with_timeout(
        self,
        *,
        label: str,
        timeout_seconds: float,
        tracked_id: list[UUID],
        cancel_event: Event,
        worker: Callable[..., AnalysisResponse],
        **kwargs: object,
    ) -> AnalysisResponse:
        """Run a sync orchestrator worker off-loop with timeout, error mapping, and summary logs."""
        started = time.perf_counter()
        lower_label = label.lower()
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    worker,
                    tracked_id=tracked_id,
                    cancel_event=cancel_event,
                    **kwargs,
                ),
                timeout=timeout_seconds,
            )
            self._log_analysis_summary(response)
            return response
        except TimeoutError as exc:
            cancel_event.set()
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            aid = tracked_id[0] if tracked_id else None
            self._mark_failed_safe(
                aid,
                error_code=ErrorCode.INFERENCE_TIMEOUT,
                message=f"{label} analysis exceeded configured timeout.",
                retryable=True,
                elapsed_ms=elapsed_ms,
            )
            raise InferenceTimeoutError(
                message=f"{label} analysis exceeded configured timeout.",
                analysis_id=aid,
            ) from exc
        except AppError:
            cancel_event.set()
            raise
        except SQLAlchemyError as exc:
            cancel_event.set()
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            aid = tracked_id[0] if tracked_id else None
            self._mark_failed_safe(
                aid,
                error_code=ErrorCode.DATABASE_ERROR,
                message="Database operation failed.",
                retryable=True,
                elapsed_ms=elapsed_ms,
            )
            logger.warning(
                f"Database error during {lower_label} analysis.",
                extra={"error_type": type(exc).__name__, "analysis_id": str(aid) if aid else None},
            )
            raise DatabaseError(
                message="Database operation failed.",
                details={"reason": type(exc).__name__},
            ) from exc
        except Exception:
            cancel_event.set()
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            aid = tracked_id[0] if tracked_id else None
            logger.exception(
                f"Unexpected error during {lower_label} analysis.",
                extra={"analysis_id": str(aid) if aid else None},
            )
            self._mark_failed_safe(
                aid,
                error_code=ErrorCode.INFERENCE_FAILURE,
                message=f"{label} analysis failed due to an unexpected runtime error.",
                retryable=True,
                elapsed_ms=elapsed_ms,
            )
            raise InferenceExecutionError(
                message=f"{label} analysis failed due to an unexpected runtime error.",
                analysis_id=aid,
            ) from None
        finally:
            cancel_event.set()

    async def analyze_text(self, request: TextAnalysisCreateRequest) -> AnalysisResponse:
        """Execute text workflow off the event loop with configured request timeout."""
        return await self._execute_with_timeout(
            label="Text",
            timeout_seconds=self._settings.text_analysis_timeout_seconds,
            tracked_id=[],
            cancel_event=Event(),
            worker=self._execute_text_sync,
            request=request,
        )

    async def analyze_image(
        self,
        *,
        file_bytes: bytes,
        original_filename: str,
        declared_mime: str,
        input_type: InputType = InputType.IMAGE,
        text: str | None = None,
        source_context: str | None = None,
        skip_cache: bool = False,
    ) -> AnalysisResponse:
        """Execute image workflow off the event loop with configured request timeout."""
        return await self._execute_with_timeout(
            label="Image",
            timeout_seconds=self._settings.image_analysis_timeout_seconds,
            tracked_id=[],
            cancel_event=Event(),
            worker=self._execute_image_sync,
            file_bytes=file_bytes,
            original_filename=original_filename,
            declared_mime=declared_mime,
            input_type=input_type,
            text=text,
            source_context=source_context,
            skip_cache=skip_cache,
        )

    async def analyze_video(
        self,
        *,
        file_bytes: bytes,
        original_filename: str,
        declared_mime: str,
        text: str | None = None,
        source_context: str | None = None,
        skip_cache: bool = False,
    ) -> AnalysisResponse:
        """Execute video workflow off the event loop with configured request timeout."""
        return await self._execute_with_timeout(
            label="Video",
            timeout_seconds=self._settings.video_analysis_timeout_seconds,
            tracked_id=[],
            cancel_event=Event(),
            worker=self._execute_video_sync,
            file_bytes=file_bytes,
            original_filename=original_filename,
            declared_mime=declared_mime,
            text=text,
            source_context=source_context,
            skip_cache=skip_cache,
        )

    def _execute_url_sync(
        self,
        request: UrlAnalysisCreateRequest,
        *,
        tracked_id: list[UUID],
        cancel_event: Event | None = None,
    ) -> AnalysisResponse:
        started = time.perf_counter()
        if request.input_type != InputType.URL:
            raise InvalidInputTypeError(
                message=f"Expected input_type 'url', received '{request.input_type.value}'."
            )

        cleaned_source_context = normalize_source_context(request.source_context)
        normalized_url = validate_and_normalize_url(
            request.url,
            allow_private_targets=self._url_fetcher._allow_private_targets,
            resolver=self._url_fetcher._resolver,
        )
        content_sha256 = compute_submission_sha256(
            input_type=InputType.URL,
            text=normalized_url,
        )
        if not request.skip_cache:
            cached_resp = self._lookup_cached_response(
                content_sha256=content_sha256,
                input_type=InputType.URL,
            )
            if cached_resp is not None:
                return cached_resp

        fetched = self._url_fetcher.fetch(normalized_url)
        _raise_if_cancelled(cancel_event)

        analysis_id = uuid4()
        tracked_id.append(analysis_id)
        resolved_context = cleaned_source_context or fetched.final_url[:500]
        snippet = (fetched.page_title or fetched.final_url)[:300]
        media_dir = self._settings.resolve_repo_path(self._settings.media_storage_dir)
        hero = fetched.downloaded_images[0] if fetched.downloaded_images else None

        with self._open_session() as db:
            repo = AnalysisRepository(db)
            created_row = repo.create(
                analysis_id=analysis_id,
                input_type=InputType.URL,
                input_text=fetched.extracted_text,
                source_context=resolved_context,
                title_or_snippet=snippet,
                content_sha256=content_sha256,
            )
            created_at = created_row.created_at
            if hero is not None:
                ext = sanitize_extension_for_mime(hero.mime_type)
                hero_sha = compute_submission_sha256(
                    input_type=InputType.IMAGE,
                    media_bytes=hero.data,
                )
                UploadedFileMetadataRepository(db).create(
                    analysis_id=analysis_id,
                    original_filename=hero.filename[:255],
                    storage_key=f"uploads/{analysis_id}{ext}",
                    mime_type=hero.mime_type,
                    size_bytes=len(hero.data),
                    sha256=hero_sha,
                    width=hero.width,
                    height=hero.height,
                )
            repo.update_stage(
                analysis_id,
                status=AnalysisStatus.PROCESSING,
                stage=(
                    PipelineStage.PROCESSING_CV_OCR
                    if hero is not None
                    else PipelineStage.PROCESSING_NLP_GEO
                ),
                progress_percent=25 if hero is not None else 35,
            )

        mod_timeout = self._settings.module_timeout_seconds
        ela_storage_key: str | None = None
        if hero is not None:
            vision_res, ocr_res, ela_storage_key = self._run_image_vision_and_ocr(
                analysis_id=analysis_id,
                file_bytes=hero.data,
                declared_mime=hero.mime_type,
                input_type=InputType.IMAGE,
                media_dir=media_dir,
                mod_timeout=mod_timeout,
                cancel_event=cancel_event,
            )
            with self._open_session() as db:
                if ela_storage_key is not None:
                    UploadedFileMetadataRepository(db).update_ela_storage_key(
                        analysis_id,
                        ela_storage_key,
                    )
                AnalysisRepository(db).update_stage(
                    analysis_id,
                    status=AnalysisStatus.PROCESSING,
                    stage=PipelineStage.PROCESSING_NLP_GEO,
                    progress_percent=65,
                )
        else:
            vision_res = VisionResult(
                status=ModuleStatus.MISSING_RESULTS,
                status_reason="No analyzable raster images were extracted from the webpage.",
                sampled_frame_count=0,
            )
            ocr_res = OCRResult(
                status=ModuleStatus.MISSING_RESULTS,
                status_reason="No analyzable raster images were extracted from the webpage.",
                frames_sampled=0,
            )

        forwarded_ocr = select_forwardable_ocr_text(ocr_res) if hero is not None else None
        _raise_if_cancelled(cancel_event)
        nlp_input_text, was_urdu_translated = self._translate_for_nlp_if_urdu(
            fetched.extracted_text
        )
        nlp_ocr_text, ocr_was_urdu = self._translate_for_nlp_if_urdu(forwarded_ocr)
        req_deadline = started + self._settings.url_analysis_timeout_seconds
        nlp_res = _run_with_timeout(
            lambda: self._nlp.analyze(user_text=nlp_input_text, ocr_text=nlp_ocr_text),
            timeout_seconds=min(mod_timeout, 25.0),
            on_failure=_fallback_nlp,
        )
        if (was_urdu_translated or ocr_was_urdu) and (
            "translated_urdu_input_for_nlp" not in nlp_res.warnings
        ):
            nlp_res = nlp_res.model_copy(
                update={"warnings": [*nlp_res.warnings, "translated_urdu_input_for_nlp"]}
            )
        _raise_if_cancelled(cancel_event)
        ocr_in_nlp = bool(forwarded_ocr and nlp_res.status in _PREDICTIVE_STATUSES)
        exif_gps = vision_res.exif.gps if (vision_res.exif and vision_res.exif.gps) else None
        passed_entities = nlp_res.entities if nlp_res.sub_models else None
        remaining_budget = max(1.0, req_deadline - time.perf_counter() - 2.0)
        geo_res, verification_res = self._run_geo_and_verification(
            entities=passed_entities,
            geo_user_text=nlp_input_text,
            geo_ocr_text=nlp_ocr_text,
            exif_gps=exif_gps,
            verify_text=nlp_input_text if was_urdu_translated else fetched.extracted_text,
            verify_title=fetched.page_title,
            source_url=fetched.final_url,
            skip_cache=request.skip_cache,
            geo_timeout=min(mod_timeout, 12.0, remaining_budget),
            verify_timeout=min(self._settings.verification_timeout_seconds, remaining_budget),
        )
        _raise_if_cancelled(cancel_event)

        url_primary_text = " ".join(
            part for part in (fetched.page_title, fetched.extracted_text[:500]) if part
        ).strip()
        url_cross_modal = compute_cross_modal_consistency(
            primary_text=url_primary_text,
            ocr_res=ocr_res,
            sentence_embedder=self._sentence_embedder,
        )
        fusion_service = _select_fusion_service(
            self._fusion,
            vision=vision_res if hero is not None else None,
        )
        fusion_res = fusion_service.fuse(
            nlp=nlp_res,
            vision=vision_res,
            ocr=ocr_res,
            geolocation=geo_res,
            cross_modal=url_cross_modal,
            ocr_text_analyzed_by_nlp=ocr_in_nlp,
        )
        fusion_res = _merge_verification_findings(fusion_res, verification_res)
        if hero is not None:
            fusion_res = _enrich_media_and_news_guidance(
                fusion_res,
                input_type=InputType.URL,
                vision=vision_res,
                nlp=nlp_res,
                verification=verification_res,
            )
        _raise_if_cancelled(cancel_event)
        self._raise_if_total_inference_failure(
            analysis_id=analysis_id,
            input_type=InputType.URL,
            started=started,
            nlp_res=nlp_res,
            vision_res=vision_res,
            fusion_overall_risk_score=fusion_res.overall_risk_score,
        )
        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        completed_at = max(utc_now(), created_at)
        final_status = _determine_analysis_status(
            nlp=nlp_res,
            vision=vision_res if hero is not None else None,
            ocr=ocr_res if hero is not None else None,
            geo=geo_res,
            fusion_status=fusion_res.status,
        )

        url_summary = UrlExtractionSummary(
            submitted_url=fetched.submitted_url,
            final_url=fetched.final_url,
            page_title=fetched.page_title,
            content_type=fetched.content_type,
            content_length_bytes=fetched.content_length_bytes,
            extracted_text_chars=fetched.extracted_text_chars,
            images_found=fetched.images_found,
            images_analyzed=1 if hero is not None else 0,
            primary_image_url=hero.source_url if hero is not None else None,
        )
        response = AnalysisResponse(
            analysis_id=analysis_id,
            input_type=InputType.URL,
            status=final_status,
            results=AnalysisResults(
                nlp=nlp_res,
                vision=vision_res,
                ocr=ocr_res,
                geolocation=geo_res,
                url_extraction=url_summary,
                verification=verification_res,
            ),
            final_result=fusion_res,
            created_at=created_at,
            completed_at=completed_at,
            processing_ms=elapsed_ms,
            cached=False,
            content_sha256=content_sha256,
            error=None,
        )

        with self._open_session() as db:
            _raise_if_cancelled(cancel_event)
            mod_repo = ModuleResultRepository(db)
            nlp_risk = nlp_res.credibility.risk_score if nlp_res.credibility is not None else None
            if hero is not None:
                self._persist_module_result(
                    mod_repo,
                    analysis_id=analysis_id,
                    module_name=ModalityName.VISION,
                    result=vision_res,
                    risk_score=vision_res.visual_risk_score,
                )
                self._persist_module_result(
                    mod_repo,
                    analysis_id=analysis_id,
                    module_name=ModalityName.OCR,
                    result=ocr_res,
                )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.NLP,
                result=nlp_res,
                risk_score=nlp_risk,
            )
            self._persist_module_result(
                mod_repo,
                analysis_id=analysis_id,
                module_name=ModalityName.GEOLOCATION,
                result=geo_res,
            )
            ExtractedLocationRepository(db).replace_for_analysis(analysis_id, geo_res.locations)
            AnalysisRepository(db).mark_completed(
                analysis_id,
                status=final_status,
                overall_risk_score=fusion_res.overall_risk_score,
                risk_tier=fusion_res.risk_tier,
                confidence=fusion_res.confidence,
                confidence_level=fusion_res.confidence_level,
                fusion_payload=fusion_res.model_dump(mode="json"),
                report_payload=response.model_dump(mode="json"),
                processing_ms=elapsed_ms,
                completed_at=completed_at,
            )

        return response

    async def analyze_url(self, request: UrlAnalysisCreateRequest) -> AnalysisResponse:
        """Execute URL fetch and multimodal workflow off the event loop with timeout."""
        return await self._execute_with_timeout(
            label="URL",
            timeout_seconds=self._settings.url_analysis_timeout_seconds,
            tracked_id=[],
            cancel_event=Event(),
            worker=self._execute_url_sync,
            request=request,
        )

    async def persist_verification_investigation(
        self,
        *,
        claim: str,
        title: str | None,
        verification: EvidenceVerificationResult,
        geolocation: GeolocationResult | None,
    ) -> AnalysisResponse | None:
        """Persist a standalone claim/question check so History, Overview, and Map reflect it."""
        if self._settings.get_database_url() is None and self._session_provider is None:
            return None
        try:
            return await asyncio.to_thread(
                self._persist_verification_sync,
                claim=claim,
                title=title,
                verification=verification,
                geolocation=geolocation,
            )
        except Exception as exc:
            logger.debug(
                "Standalone verification persistence skipped cleanly.",
                extra={"error_type": type(exc).__name__},
            )
            return None

    def _persist_verification_sync(
        self,
        *,
        claim: str,
        title: str | None,
        verification: EvidenceVerificationResult,
        geolocation: GeolocationResult | None,
    ) -> AnalysisResponse:
        from shared.contracts.enums import RiskTier

        analysis_id = uuid4()
        key_findings = build_verification_key_findings(verification)
        summary = (
            verification.grounded_summary
            or verification.status_reason
            or "External evidence investigation completed."
        )[:2000]
        fusion_res = FusionResult(
            status=ModuleStatus.INSUFFICIENT_INPUT,
            status_reason=(
                "Standalone claim/question verification without linguistic stylistic scoring."
            ),
            overall_risk_score=None,
            risk_tier=RiskTier.INCONCLUSIVE,
            assessment_label="insufficient_evidence",
            summary=summary,
            evaluated_modalities=[ModalityName.GEOLOCATION] if geolocation is not None else [],
            unavailable_modalities=[ModalityName.NLP],
            key_findings=key_findings[:10],
            processing_ms=verification.processing_ms,
        )
        final_status = (
            AnalysisStatus.COMPLETED
            if verification.status == "completed"
            else AnalysisStatus.PARTIAL
        )
        with self._open_session() as db:
            repo = AnalysisRepository(db)
            created_row = repo.create(
                analysis_id=analysis_id,
                input_type=InputType.TEXT,
                input_text=claim,
                source_context=title,
                title_or_snippet=claim[:300],
            )
            created_at = created_row.created_at
            completed_at = max(utc_now(), created_at)
            response = AnalysisResponse(
                analysis_id=analysis_id,
                input_type=InputType.TEXT,
                status=final_status,
                results=AnalysisResults(
                    geolocation=geolocation,
                    verification=verification,
                ),
                final_result=fusion_res,
                created_at=created_at,
                completed_at=completed_at,
                processing_ms=verification.processing_ms,
                cached=verification.cache_hit,
                content_sha256=None,
                error=None,
            )
            if geolocation is not None:
                mod_repo = ModuleResultRepository(db)
                self._persist_module_result(
                    mod_repo,
                    analysis_id=analysis_id,
                    module_name=ModalityName.GEOLOCATION,
                    result=geolocation,
                )
                ExtractedLocationRepository(db).replace_for_analysis(
                    analysis_id, geolocation.locations
                )
            repo.mark_completed(
                analysis_id,
                status=final_status,
                overall_risk_score=fusion_res.overall_risk_score,
                risk_tier=fusion_res.risk_tier,
                confidence=fusion_res.confidence,
                confidence_level=fusion_res.confidence_level,
                fusion_payload=fusion_res.model_dump(mode="json"),
                report_payload=response.model_dump(mode="json"),
                processing_ms=verification.processing_ms,
                completed_at=completed_at,
            )
            return response

    def _list_analyses_sync(self, query: AnalysisHistoryQuery) -> AnalysisHistory:
        reject_null_bytes(query.search, field_name="search")
        with self._open_session() as db:
            return AnalysisRepository(db).get_history_page(query)

    async def list_analyses(self, query: AnalysisHistoryQuery) -> AnalysisHistory:
        """Query paginated analysis history off the event loop."""
        try:
            return await asyncio.to_thread(self._list_analyses_sync, query)
        except SQLAlchemyError as exc:
            logger.warning(
                "Database error listing analyses.",
                extra={"error_type": type(exc).__name__},
            )
            raise DatabaseError(
                message="Database operation failed.",
                details={"reason": type(exc).__name__},
            ) from exc

    def _get_analysis_sync(self, analysis_id: UUID) -> AnalysisResponse:
        with self._open_session() as db:
            record = AnalysisRepository(db).get_by_id(analysis_id, include_relations=True)
            if record is None:
                raise NotFoundError(
                    message=f"Analysis '{analysis_id}' was not found.",
                    analysis_id=analysis_id,
                )
            if record.report_payload:
                return AnalysisResponse.model_validate(record.report_payload)

            err_obj: ErrorDetail | None = None
            if record.error_payload:
                err_obj = ErrorDetail.model_validate(record.error_payload)
            elif record.status == AnalysisStatus.FAILED:
                err_obj = ErrorDetail(
                    code=record.error_code or ErrorCode.INTERNAL_ERROR,
                    message=record.error_message or "Analysis failed.",
                    retryable=True,
                )

            return AnalysisResponse(
                analysis_id=record.id,
                input_type=record.input_type,
                status=record.status,
                results=AnalysisResults(),
                final_result=None,
                created_at=record.created_at,
                completed_at=record.completed_at,
                processing_ms=record.processing_ms,
                cached=record.cached,
                content_sha256=record.content_sha256,
                error=err_obj,
            )

    async def get_analysis(self, analysis_id: UUID) -> AnalysisResponse:
        """Fetch an AnalysisResponse by ID or raise NotFoundError."""
        try:
            return await asyncio.to_thread(self._get_analysis_sync, analysis_id)
        except SQLAlchemyError as exc:
            logger.warning(
                "Database error fetching analysis.",
                extra={"error_type": type(exc).__name__, "analysis_id": str(analysis_id)},
            )
            raise DatabaseError(
                message="Database operation failed.",
                details={"reason": type(exc).__name__},
            ) from exc

    def _delete_analysis_sync(self, analysis_id: UUID) -> None:
        with self._open_session() as db:
            deleted = AnalysisRepository(db).delete_by_id(analysis_id)
            if not deleted:
                raise NotFoundError(
                    message=f"Analysis '{analysis_id}' was not found.",
                    analysis_id=analysis_id,
                )
        media_dir = self._settings.resolve_repo_path(self._settings.media_storage_dir)
        cleanup_persisted_artifacts(media_storage_dir=media_dir, analysis_id=analysis_id)

    async def delete_analysis(self, analysis_id: UUID) -> None:
        """Delete a persisted analysis record and derivative artifacts."""
        try:
            await asyncio.to_thread(self._delete_analysis_sync, analysis_id)
        except SQLAlchemyError as exc:
            logger.warning(
                "Database error deleting analysis.",
                extra={"error_type": type(exc).__name__, "analysis_id": str(analysis_id)},
            )
            raise DatabaseError(
                message="Database operation failed.",
                details={"reason": type(exc).__name__},
            ) from exc
