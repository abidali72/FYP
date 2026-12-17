"""GeolocationService orchestrating geoparsing, caching, Nominatim, and EXIF GPS."""

import time
from collections.abc import Sequence
from threading import Lock

from ai.base.registry import ModelRegistry, RegistryError
from ai.geolocation.caching.memory_cache import InMemoryGeocodingCache, TieredGeocodingCache
from ai.geolocation.caching.sqlite_cache import SQLiteGeocodingCache
from ai.geolocation.config import GeolocationConfig
from ai.geolocation.extraction.ner import (
    GeoEntityExtractorProtocol,
    GeoModelUnavailableError,
    LocationMention,
    SpacyGeoExtractor,
    filter_named_entities,
)
from ai.geolocation.extraction.normalizer import (
    US_STATE_NAMES,
    infer_country_iso2,
    make_geocode_cache_key,
)
from ai.geolocation.geocoding.nominatim_client import (
    GeocoderClientProtocol,
    GeocoderOfflineError,
    GeocoderRateLimitedError,
    NominatimGeocoderClient,
)
from ai.geolocation.resolution.disambiguator import (
    detect_exif_coordinate_conflict,
    disambiguate_candidates,
    extract_document_context,
)
from shared.contracts.base import LOW_CONFIDENCE_THRESHOLD
from shared.contracts.common import ModelMetadata
from shared.contracts.enums import (
    GeocoderProvider,
    LocationEntityType,
    LocationProvenance,
    ModuleStatus,
)
from shared.contracts.geolocation import (
    GeolocationResult,
    ResolvedLocation,
    UnresolvedLocationMention,
)
from shared.contracts.nlp import NamedEntity
from shared.contracts.vision import GPSCoordinates
from shared.interfaces.geocoder import CachedGeocodeEntry, GeocodingCacheProtocol


class GeolocationService:
    """Complete geospatial intelligence service implementing GeolocationServiceProtocol."""

    def __init__(
        self,
        config: GeolocationConfig | None = None,
        *,
        registry: ModelRegistry | None = None,
        extractor: GeoEntityExtractorProtocol | None = None,
        geocoder: GeocoderClientProtocol | None = None,
        cache: GeocodingCacheProtocol | None = None,
    ) -> None:
        self.config = config or GeolocationConfig()
        self._explicit_registry = registry
        self._injected_extractor = extractor
        self._injected_geocoder = geocoder
        self._injected_cache = cache

        self._lock = Lock()
        self._loaded = False
        self._extractor: GeoEntityExtractorProtocol | None = extractor
        self._geocoder: GeocoderClientProtocol | None = geocoder
        self._cache: GeocodingCacheProtocol | None = cache
        self._extractor_error: str | None = None
        self._warnings: list[str] = []

    def reload(self) -> None:
        """Reset lazy-loaded extractor/geocoder state while preserving explicit injections."""
        with self._lock:
            self._loaded = False
            self._extractor = self._injected_extractor
            self._geocoder = self._injected_geocoder
            self._cache = self._injected_cache
            self._extractor_error = None
            self._warnings = []

    def _ensure_initialized(self) -> None:
        with self._lock:
            if self._loaded:
                return

            warnings: list[str] = []
            if self._injected_extractor is None:
                try:
                    registry = (
                        self._explicit_registry
                        if self._explicit_registry is not None
                        else ModelRegistry.load(self.config.registry_path)
                    )
                except RegistryError as exc:
                    warnings.append(f"registry_error:{type(exc).__name__}")
                    registry = ModelRegistry(
                        schema_version="1.0",
                        models={},
                        artifacts_root=self.config.registry_path.parent,
                    )
                try:
                    self._extractor = SpacyGeoExtractor.from_registry_or_fallback(
                        registry,
                        self.config,
                    )
                except GeoModelUnavailableError as exc:
                    self._extractor = None
                    self._extractor_error = str(exc)

            if self._geocoder is None:
                self._geocoder = NominatimGeocoderClient(self.config)

            if self._cache is None:
                l1 = InMemoryGeocodingCache(
                    max_entries=self.config.cache_max_entries,
                    ttl_seconds=self.config.cache_ttl_seconds,
                    negative_ttl_seconds=self.config.negative_cache_ttl_seconds,
                )
                l2: GeocodingCacheProtocol | None = None
                if self.config.sqlite_cache_path is not None:
                    l2 = SQLiteGeocodingCache(
                        self.config.sqlite_cache_path,
                        ttl_seconds=self.config.cache_ttl_seconds,
                        negative_ttl_seconds=self.config.negative_cache_ttl_seconds,
                    )
                self._cache = TieredGeocodingCache(l1, l2)

            self._warnings = warnings
            self._loaded = True

    _US_GEORGIA_CITIES = frozenset(
        {"atlanta", "savannah", "augusta", "macon", "athens", "marietta"}
    )

    def _build_query_string(self, mention: LocationMention) -> tuple[str, str | None]:
        if mention.paired_qualifier:
            cc = infer_country_iso2(mention.paired_qualifier)
            if cc is None:
                qual_key = mention.paired_qualifier.strip().lower()
                if qual_key in US_STATE_NAMES and (
                    qual_key != "georgia"
                    or mention.normalized_name.strip().lower() in self._US_GEORGIA_CITIES
                ):
                    cc = "US"
            return f"{mention.normalized_name}, {mention.paired_qualifier}", cc
        return mention.normalized_name, None

    def _lookup_candidates(
        self,
        mention: LocationMention,
        *,
        online_queries_used: list[int],
        warnings: list[str],
    ) -> tuple[CachedGeocodeEntry | None, str | None]:
        assert self._cache is not None
        assert self._geocoder is not None

        query_str, country_bias = self._build_query_string(mention)
        cache_key = make_geocode_cache_key(
            mention.normalized_name,
            qualifier=mention.paired_qualifier,
            country_bias=country_bias,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached, None

        if online_queries_used[0] >= self.config.max_online_queries_per_call:
            if "max_online_geocoder_queries_reached" not in warnings:
                warnings.append("max_online_geocoder_queries_reached")
            return None, "rate_limited"

        online_queries_used[0] += 1
        try:
            candidates = self._geocoder.geocode_candidates(
                query_str,
                country_codes=country_bias,
            )
        except GeocoderRateLimitedError:
            if "nominatim_rate_limited" not in warnings:
                warnings.append("nominatim_rate_limited")
            return None, "rate_limited"
        except GeocoderOfflineError:
            if "nominatim_offline" not in warnings:
                warnings.append("nominatim_offline")
            return None, "geocoder_offline"

        entry = CachedGeocodeEntry(
            query_key=cache_key,
            candidates=tuple(candidates),
            is_negative_hit=(len(candidates) == 0),
            provider=GeocoderProvider.NOMINATIM,
        )
        self._cache.put(entry)
        return entry, None

    def analyze(
        self,
        *,
        entities: Sequence[NamedEntity] | None = None,
        user_text: str | None = None,
        ocr_text: str | None = None,
        exif_gps: GPSCoordinates | None = None,
    ) -> GeolocationResult:
        """Resolve filtered geographical entities and optional EXIF GPS coordinates."""
        started = time.perf_counter()
        self._ensure_initialized()
        warnings: list[str] = list(self._warnings)

        has_text = bool((user_text and user_text.strip()) or (ocr_text and ocr_text.strip()))
        ner_meta: ModelMetadata | None = None
        mentions: list[LocationMention] = []

        if entities is not None:
            mentions = filter_named_entities(
                entities,
                user_text=user_text,
                ocr_text=ocr_text,
                config=self.config,
            )
        elif has_text:
            if self._extractor is None:
                if exif_gps is None:
                    return GeolocationResult(
                        status=ModuleStatus.UNAVAILABLE_MODEL,
                        status_reason=(
                            self._extractor_error or "No spaCy NER geoparsing model is available."
                        ),
                        warnings=warnings,
                        processing_ms=int((time.perf_counter() - started) * 1000),
                    )
                warnings.append("geo_ner_unavailable")
            else:
                ner_started = time.perf_counter()
                mentions = self._extractor.extract_mentions(
                    user_text=user_text,
                    ocr_text=ocr_text,
                )
                ner_ms = int((time.perf_counter() - ner_started) * 1000)
                ner_meta = self._extractor.metadata.model_copy(update={"latency_ms": ner_ms})

        # Deduplicate repeated identical mentions per provenance to keep pins concise.
        unique_mentions: list[LocationMention] = []
        seen_mention_keys: set[tuple[str, str, LocationProvenance]] = set()
        for mention in mentions:
            key = (
                mention.normalized_name.lower(),
                (mention.paired_qualifier or "").lower(),
                mention.provenance,
            )
            if key not in seen_mention_keys:
                seen_mention_keys.add(key)
                unique_mentions.append(mention)

        doc_context = extract_document_context(
            unique_mentions,
            user_text=user_text,
            ocr_text=ocr_text,
        )

        text_locations: list[ResolvedLocation] = []
        unresolved: list[UnresolvedLocationMention] = []
        online_queries_used = [0]

        for mention in unique_mentions:
            cached_entry, error_reason = self._lookup_candidates(
                mention,
                online_queries_used=online_queries_used,
                warnings=warnings,
            )
            if error_reason is not None or cached_entry is None:
                unresolved.append(
                    UnresolvedLocationMention(
                        surface_form=mention.surface_form,
                        entity_type=mention.entity_type,
                        provenance=mention.provenance,
                        reason=error_reason or "geocoder_offline",  # type: ignore[arg-type]
                    )
                )
                continue

            if cached_entry.is_negative_hit or not cached_entry.candidates:
                unresolved.append(
                    UnresolvedLocationMention(
                        surface_form=mention.surface_form,
                        entity_type=mention.entity_type,
                        provenance=mention.provenance,
                        reason="no_match",
                    )
                )
                continue

            outcome = disambiguate_candidates(
                mention,
                cached_entry.candidates,
                doc_context=doc_context,
                provider=cached_entry.provider,
                config=self.config,
            )
            if isinstance(outcome, ResolvedLocation):
                text_locations.append(outcome)
            else:
                unresolved.append(outcome)

        all_locations: list[ResolvedLocation] = list(text_locations)
        exif_present = exif_gps is not None
        conflict_detected = False
        conflict_summary: str | None = None

        if exif_gps is not None:
            exif_loc = ResolvedLocation(
                surface_form="EXIF GPS",
                resolved_name=f"EXIF GPS ({exif_gps.latitude:.4f}, {exif_gps.longitude:.4f})",
                entity_type=LocationEntityType.EXIF_GPS,
                provenance=LocationProvenance.EXIF_GPS,
                latitude=exif_gps.latitude,
                longitude=exif_gps.longitude,
                country_code=None,
                admin_level="exif_gps",
                provider=GeocoderProvider.EXIF_METADATA,
                confidence=0.95,
                context_snippet="Embedded image EXIF GPS metadata.",
                ambiguity_note=None,
            )
            conflict_detected, conflict_summary = detect_exif_coordinate_conflict(
                exif_loc,
                text_locations,
                threshold_km=self.config.conflict_distance_km,
            )
            all_locations.append(exif_loc)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if not all_locations:
            reason = (
                "Detected location mentions could not be resolved to verified coordinates."
                if unresolved
                else "No geographical entities or EXIF GPS coordinates found."
            )
            return GeolocationResult(
                status=ModuleStatus.MISSING_RESULTS,
                status_reason=reason,
                confidence=None,
                model_meta=ner_meta,
                warnings=warnings,
                processing_ms=elapsed_ms,
                locations=[],
                unresolved_mentions=unresolved,
                exif_gps_present=exif_present,
                coordinate_conflict_detected=False,
                conflict_summary=None,
            )

        mean_conf = round(sum(loc.confidence for loc in all_locations) / len(all_locations), 4)
        status = (
            ModuleStatus.SUCCESS
            if mean_conf >= LOW_CONFIDENCE_THRESHOLD
            else ModuleStatus.LOW_CONFIDENCE
        )
        status_reason = (
            "One or more location mentions were resolved with low disambiguation confidence."
            if status == ModuleStatus.LOW_CONFIDENCE
            else None
        )
        return GeolocationResult(
            status=status,
            status_reason=status_reason,
            confidence=mean_conf,
            model_meta=ner_meta,
            warnings=warnings,
            processing_ms=elapsed_ms,
            locations=all_locations,
            unresolved_mentions=unresolved,
            exif_gps_present=exif_present,
            coordinate_conflict_detected=conflict_detected,
            conflict_summary=conflict_summary,
        )
