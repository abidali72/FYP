"""FastAPI v1 routes for text/image/video analysis and history management."""

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile

from ai.nlp.inference.urdu_translator import contains_urdu_script
from ai.nlp.preprocessing.text import count_alphabetic_tokens, normalize_text
from app.core.analysis_access import analysis_access
from app.core.exceptions import InferenceTimeoutError, TextLengthValidationError
from app.dependencies import (
    AnalysisOrchestratorDep,
    GeolocationServiceDep,
    SettingsDep,
    UploadLimitsDep,
    VerificationServiceDep,
)
from app.dependencies.access import bind_analysis_access, require_verification_access
from app.dependencies.services import get_urdu_translator
from app.schemas.analysis import (
    AnalysisResponse,
    FactVerifyRequest,
    FactVerifyResponse,
    TextAnalysisCreateRequest,
    UrlAnalysisCreateRequest,
)
from app.schemas.errors import ErrorCode
from app.schemas.history import AnalysisHistory, AnalysisHistoryQuery
from app.services.verification_service import build_proof_markdown
from app.utils.uploads import (
    read_upload_with_limit,
    reject_null_bytes,
    sanitize_upload_filename,
    validate_content_type,
)
from shared.contracts.enums import AnalysisStatus, InputType, RiskTier
from shared.contracts.geolocation import GeolocationResult

router = APIRouter(dependencies=[Depends(bind_analysis_access)])
verification_router = APIRouter(dependencies=[Depends(require_verification_access)])


@router.post(
    "/analyze/text",
    response_model=AnalysisResponse,
    summary="Analyze English news text or social claim",
)
async def analyze_text(
    payload: TextAnalysisCreateRequest,
    orchestrator: AnalysisOrchestratorDep,
) -> AnalysisResponse:
    """Run NLP -> Geolocation -> Fusion pipeline and persist the unified report."""
    return await orchestrator.analyze_text(payload)


@router.post(
    "/analyze/url",
    response_model=AnalysisResponse,
    summary="Fetch article URL and run multimodal credibility and verification pipeline",
)
async def analyze_url(
    payload: UrlAnalysisCreateRequest,
    orchestrator: AnalysisOrchestratorDep,
) -> AnalysisResponse:
    """Fetch HTML article text & images -> Vision/OCR -> NLP/Geo/Verification -> Fusion."""
    return await orchestrator.analyze_url(payload)


@verification_router.post(
    "/verify",
    response_model=FactVerifyResponse,
    summary="Investigate a claim and return cited evidence",
)
async def verify_fact(
    request: Request,
    response: Response,
    payload: FactVerifyRequest,
    verification_service: VerificationServiceDep,
    geolocation_service: GeolocationServiceDep,
    orchestrator: AnalysisOrchestratorDep,
    settings: SettingsDep,
) -> FactVerifyResponse:
    """Retrieve live evidence and return a cited report for the submitted claim."""
    reject_null_bytes(payload.claim, field_name="claim")
    cleaned = payload.claim.strip()
    alpha_tokens = count_alphabetic_tokens(normalize_text(cleaned))
    if len(cleaned) < 10 or alpha_tokens < 3:
        raise TextLengthValidationError(
            error_code=ErrorCode.TEXT_TOO_SHORT,
            message=(
                f"Submitted fact has {len(cleaned)} characters and {alpha_tokens} alphabetic "
                "words. Enter at least 10 characters and 3 alphabetic words to verify."
            ),
        )
    cleaned_title = payload.title.strip() if payload.title else None
    if cleaned_title == "":
        cleaned_title = None
    geo_input = f"{cleaned_title}. {cleaned}" if cleaned_title else cleaned

    def _geo_analyze_sync() -> GeolocationResult:
        resolved_geo_text = geo_input
        if contains_urdu_script(resolved_geo_text):
            override = request.app.dependency_overrides.get(get_urdu_translator)
            translator = override() if override is not None else get_urdu_translator(settings)
            if translator is not None and getattr(translator, "is_available", lambda: False)():
                try:
                    translated = translator.translate_texts([resolved_geo_text[:1200]])  # type: ignore[attr-defined]
                    if translated and translated[0].strip():
                        resolved_geo_text = translated[0].strip()
                except Exception:
                    pass
        return geolocation_service.analyze(user_text=resolved_geo_text)

    async def _run_verify_geolocation() -> GeolocationResult | None:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_geo_analyze_sync),
                timeout=min(settings.module_timeout_seconds, 15.0),
            )
        except Exception:
            return None

    geo_task = asyncio.create_task(_run_verify_geolocation())
    try:
        verification = await asyncio.wait_for(
            asyncio.to_thread(
                verification_service.verify,
                text=cleaned,
                title=cleaned_title,
                include_title_as_claim=False,
                skip_cache=payload.skip_cache,
            ),
            timeout=settings.verification_timeout_seconds,
        )
    except TimeoutError as exc:
        geo_task.cancel()
        raise InferenceTimeoutError(
            message="Live fact verification exceeded the configured timeout."
        ) from exc

    geolocation = await geo_task
    persisted_analysis: AnalysisResponse | None = None
    if settings.get_database_url() is not None:
        if analysis_access.get() is not None:
            persisted_analysis = await orchestrator.persist_verification_investigation(
                claim=cleaned,
                title=cleaned_title,
                verification=verification,
                geolocation=geolocation,
            )
        else:
            try:
                async with asynccontextmanager(bind_analysis_access)(request, response, settings):
                    persisted_analysis = await orchestrator.persist_verification_investigation(
                        claim=cleaned,
                        title=cleaned_title,
                        verification=verification,
                        geolocation=geolocation,
                    )
            except Exception:
                persisted_analysis = None

    return FactVerifyResponse(
        claim=cleaned,
        verification=verification,
        proof_markdown=build_proof_markdown(cleaned, verification),
        geolocation=geolocation,
        analysis=persisted_analysis,
    )


@router.post(
    "/analyze/image",
    response_model=AnalysisResponse,
    summary="Analyze uploaded image, meme, or screenshot",
)
async def analyze_image(
    orchestrator: AnalysisOrchestratorDep,
    limits: UploadLimitsDep,
    file: Annotated[UploadFile, File(...)],
    input_type: Annotated[InputType, Form()] = InputType.IMAGE,
    text: Annotated[str | None, Form()] = None,
    source_context: Annotated[str | None, Form()] = None,
    skip_cache: Annotated[bool, Form()] = False,
) -> AnalysisResponse:
    """Run Vision + OCR -> NLP -> Geolocation -> Fusion pipeline cleanly off the event loop."""
    try:
        declared_mime = validate_content_type(file.content_type, limits.allowed_image_mime_types)
        file_bytes = await read_upload_with_limit(
            file,
            max_bytes=limits.max_image_size_bytes,
            chunk_size=limits.upload_chunk_size_bytes,
        )
        original_filename = sanitize_upload_filename(
            file.filename,
            default_stem="image",
            mime_type=declared_mime,
        )
    finally:
        await file.close()

    return await orchestrator.analyze_image(
        file_bytes=file_bytes,
        original_filename=original_filename,
        declared_mime=declared_mime,
        input_type=input_type,
        text=text,
        source_context=source_context,
        skip_cache=skip_cache,
    )


@router.post(
    "/analyze/video",
    response_model=AnalysisResponse,
    summary="Analyze uploaded video clip (<= 300s)",
)
async def analyze_video(
    orchestrator: AnalysisOrchestratorDep,
    limits: UploadLimitsDep,
    file: Annotated[UploadFile, File(...)],
    text: Annotated[str | None, Form()] = None,
    source_context: Annotated[str | None, Form()] = None,
    skip_cache: Annotated[bool, Form()] = False,
) -> AnalysisResponse:
    """Sample bounded OpenCV frames -> Vision + OCR -> NLP -> Geolocation -> Fusion."""
    try:
        declared_mime = validate_content_type(file.content_type, limits.allowed_video_mime_types)
        file_bytes = await read_upload_with_limit(
            file,
            max_bytes=limits.max_video_size_bytes,
            chunk_size=limits.upload_chunk_size_bytes,
        )
        original_filename = sanitize_upload_filename(
            file.filename,
            default_stem="video",
            mime_type=declared_mime,
        )
    finally:
        await file.close()

    return await orchestrator.analyze_video(
        file_bytes=file_bytes,
        original_filename=original_filename,
        declared_mime=declared_mime,
        text=text,
        source_context=source_context,
        skip_cache=skip_cache,
    )


@router.get(
    "/analyses",
    response_model=AnalysisHistory,
    summary="List paginated analysis history",
)
async def list_analyses(
    orchestrator: AnalysisOrchestratorDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    input_type: Annotated[InputType | None, Query()] = None,
    status: Annotated[AnalysisStatus | None, Query()] = None,
    risk_tier: Annotated[RiskTier | None, Query()] = None,
    search: Annotated[str | None, Query(max_length=200)] = None,
) -> AnalysisHistory:
    """Return paginated and filtered analysis summaries from persistence."""
    query = AnalysisHistoryQuery(
        page=page,
        page_size=page_size,
        input_type=input_type,
        status=status,
        risk_tier=risk_tier,
        search=search,
    )
    return await orchestrator.list_analyses(query)


@router.get(
    "/analyses/{analysis_id}",
    response_model=AnalysisResponse,
    summary="Fetch full persisted analysis report by ID",
)
async def get_analysis(
    analysis_id: UUID,
    orchestrator: AnalysisOrchestratorDep,
) -> AnalysisResponse:
    """Retrieve a persisted AnalysisResponse by UUID."""
    return await orchestrator.get_analysis(analysis_id)


@router.delete(
    "/analyses/{analysis_id}",
    status_code=204,
    summary="Delete a persisted analysis record and derivative artifacts",
)
async def delete_analysis(
    analysis_id: UUID,
    orchestrator: AnalysisOrchestratorDep,
) -> Response:
    """Delete a stored analysis and cascade-remove module results and locations."""
    await orchestrator.delete_analysis(analysis_id)
    return Response(status_code=204)
