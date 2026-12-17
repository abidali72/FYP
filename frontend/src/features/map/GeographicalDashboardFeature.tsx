import {
  ArrowRight,
  ArrowUpRight,
  History,
  MapPin,
  MapPinOff,
  RotateCcw,
  Search,
  ScanLine,
} from "lucide-react";
import { CountryLayer, WorldMap } from "../../components/map/WorldMap";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  BaseMapViewport,
  type MapAnalysisContext,
} from "../../components/map/BaseMapViewport";
import { ErrorAlert, LoadingState, RiskTierBadge } from "../../components/ui";
import { useAnalysisSession } from "../../hooks";
import { getAnalysis, listAnalyses } from "../../services";
import type {
  AnalysisHistoryItem,
  AnalysisResponse,
  LocationEntityType,
  LocationProvenance,
} from "../../types";
import {
  deriveHistoryAssessmentLabel,
  formatLocationHierarchy,
  formatLocationProvenance,
  formatModuleStatus,
  formatScorePercent,
  formatTimestamp,
  isRequestCanceled,
  isValidCoordinatePair,
  normalizeApiError,
  resolveCountryName,
  type NormalizedApiError,
} from "../../utils";

export function GeographicalDashboardFeature() {
  const [searchParams, setSearchParams] = useSearchParams();
  const { recentResponses, latestResponse, getCachedAnalysis } =
    useAnalysisSession();

  const requestedId = searchParams.get("analysisId") ?? "";

  const [historyItems, setHistoryItems] = useState<AnalysisHistoryItem[]>([]);
  const [activeReport, setActiveReport] = useState<AnalysisResponse | null>(
    () =>
      requestedId ? (getCachedAnalysis(requestedId) ?? null) : latestResponse,
  );
  const [provenanceFilter, setProvenanceFilter] = useState<
    LocationProvenance | "all"
  >("all");
  const [countryFilter, setCountryFilter] = useState<string>("all");
  const [entityTypeFilter, setEntityTypeFilter] = useState<
    LocationEntityType | "all"
  >("all");
  const [locationSearch, setLocationSearch] = useState("");
  const [selectedLocationIdx, setSelectedLocationIdx] = useState<number | null>(
    null,
  );
  const [loading, setLoading] = useState(Boolean(requestedId && !activeReport));
  const [listing, setListing] = useState(true);
  const [listError, setListError] = useState<NormalizedApiError | null>(null);
  const [attempt, retry] = useState(0);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const mapSectionRef = useRef<HTMLDivElement | null>(null);

  const focusLocationPin = (idx: number) => {
    setSelectedLocationIdx(idx);
    mapSectionRef.current?.scrollIntoView?.({
      behavior: "smooth",
      block: "nearest",
    });
  };

  useEffect(() => {
    const controller = new AbortController();
    setListError(null);
    setListing(true);
    void (async () => {
      try {
        const res = await listAnalyses(
          { page: 1, page_size: 20 },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setHistoryItems(res.items);
          if (!requestedId && !latestResponse && res.items.length > 0) {
            const withGeo =
              res.items.find((item) => item.location_count > 0) ?? res.items[0];
            setSearchParams(
              { analysisId: withGeo.analysis_id },
              { replace: true },
            );
          }
        }
      } catch (err: unknown) {
        if (!isRequestCanceled(err) && !controller.signal.aborted) {
          setListError(normalizeApiError(err));
        }
      } finally {
        if (!controller.signal.aborted) setListing(false);
      }
    })();

    return () => controller.abort();
  }, [latestResponse, requestedId, setSearchParams, attempt]);

  useEffect(() => {
    setSelectedLocationIdx(null);
    setError(null);
    setLoading(false);
    if (!requestedId) {
      setActiveReport(latestResponse);
      return;
    }

    const cached = getCachedAnalysis(requestedId);
    if (cached) {
      setActiveReport(cached);
      return;
    }

    const controller = new AbortController();
    setActiveReport(null);
    setLoading(true);

    void (async () => {
      try {
        const fetched = await getAnalysis(requestedId, controller.signal);
        if (!controller.signal.aborted) {
          setActiveReport(fetched);
          setLoading(false);
        }
      } catch (err: unknown) {
        if (!isRequestCanceled(err) && !controller.signal.aborted) {
          setError(normalizeApiError(err));
          setLoading(false);
        }
      }
    })();

    return () => controller.abort();
  }, [getCachedAnalysis, latestResponse, requestedId, attempt]);

  const geo = activeReport?.results.geolocation ?? null;

  const countryOptions = useMemo(() => {
    const map = new Map<string, string>();
    for (const loc of geo?.locations ?? []) {
      const code = loc.country_code?.trim().toUpperCase();
      if (code) {
        map.set(code, resolveCountryName(code) ?? code);
      }
    }
    return Array.from(map.entries()).sort((a, b) => a[1].localeCompare(b[1]));
  }, [geo?.locations]);

  const normalizedQuery = locationSearch.trim().toLowerCase();

  const resolvedLocations = useMemo(
    () =>
      (geo?.locations ?? []).filter((loc) => {
        if (!isValidCoordinatePair(loc.latitude, loc.longitude)) {
          return false;
        }
        if (provenanceFilter !== "all" && loc.provenance !== provenanceFilter) {
          return false;
        }
        if (
          countryFilter !== "all" &&
          (loc.country_code?.toUpperCase() ?? "") !== countryFilter
        ) {
          return false;
        }
        if (
          entityTypeFilter !== "all" &&
          loc.entity_type !== entityTypeFilter
        ) {
          return false;
        }
        if (normalizedQuery) {
          const countryName =
            resolveCountryName(loc.country_code)?.toLowerCase() ?? "";
          const haystack = [
            loc.resolved_name,
            loc.surface_form,
            loc.country_code ?? "",
            countryName,
            loc.context_snippet ?? "",
          ]
            .join(" ")
            .toLowerCase();
          if (!haystack.includes(normalizedQuery)) {
            return false;
          }
        }
        return true;
      }),
    [
      countryFilter,
      entityTypeFilter,
      geo?.locations,
      normalizedQuery,
      provenanceFilter,
    ],
  );

  const unresolvedMentions = useMemo(
    () =>
      (geo?.unresolved_mentions ?? []).filter((u) => {
        if (countryFilter !== "all") return false;
        if (provenanceFilter !== "all" && u.provenance !== provenanceFilter) {
          return false;
        }
        if (entityTypeFilter !== "all" && u.entity_type !== entityTypeFilter) {
          return false;
        }
        if (normalizedQuery) {
          return u.surface_form.toLowerCase().includes(normalizedQuery);
        }
        return true;
      }),
    [
      countryFilter,
      entityTypeFilter,
      geo?.unresolved_mentions,
      normalizedQuery,
      provenanceFilter,
    ],
  );

  const hasActiveFilters =
    provenanceFilter !== "all" ||
    countryFilter !== "all" ||
    entityTypeFilter !== "all" ||
    locationSearch.trim() !== "";

  const resetFilters = () => {
    setProvenanceFilter("all");
    setCountryFilter("all");
    setEntityTypeFilter("all");
    setLocationSearch("");
    setSelectedLocationIdx(null);
  };

  const selectableIds = Array.from(
    new Map<string, string>([
      ...(activeReport
        ? [
            [
              activeReport.analysis_id,
              `${activeReport.input_type} · ${activeReport.analysis_id.slice(0, 8)}`,
            ] as [string, string],
          ]
        : []),
      ...recentResponses.map((r): [string, string] => [
        r.analysis_id,
        `${r.input_type} · ${r.analysis_id.slice(0, 8)}`,
      ]),
      ...historyItems.map((h): [string, string] => [
        h.analysis_id,
        `${h.input_type} · ${h.title_or_snippet ? h.title_or_snippet.slice(0, 40) : h.analysis_id.slice(0, 8)}`,
      ]),
    ]).entries(),
  );

  const credibilityScore =
    activeReport?.final_result?.overall_risk_score !== null &&
    activeReport?.final_result?.overall_risk_score !== undefined
      ? Math.max(
          0,
          Math.min(1, 1 - activeReport.final_result.overall_risk_score),
        )
      : null;

  const analysisContext: MapAnalysisContext | null = activeReport
    ? {
        analysisId: activeReport.analysis_id,
        inputType: activeReport.input_type,
        status: activeReport.status,
        assessmentLabel: deriveHistoryAssessmentLabel(
          activeReport.final_result?.risk_tier ?? null,
          activeReport.status,
        ),
        riskTier: activeReport.final_result?.risk_tier ?? null,
        credibilityScore,
      }
    : null;

  const totalRawCoordinates = (geo?.locations ?? []).filter((loc) =>
    isValidCoordinatePair(loc.latitude, loc.longitude),
  ).length;
  const isFilteredOut =
    hasActiveFilters &&
    resolvedLocations.length === 0 &&
    (totalRawCoordinates > 0 || unresolvedMentions.length === 0);
  const missing = error?.code === "ANALYSIS_NOT_FOUND" || error?.status === 404;
  const failure = error ?? (!activeReport ? listError : null);
  const busy = loading || (listing && !requestedId && !activeReport);
  const canFilter =
    totalRawCoordinates > 0 || Boolean(geo?.unresolved_mentions?.length);
  const emptyTitle = missing
    ? "Report unavailable"
    : failure
      ? "Couldn’t load locations"
      : isFilteredOut
        ? "No coordinates match active filters"
        : "No coordinates to display";
  const emptyText = missing
    ? "We couldn’t find this analysis in the current workspace."
    : failure
      ? failure.message
      : isFilteredOut
        ? "Try another search or clear your filters."
        : activeReport
          ? "No coordinates found for this analysis."
          : "Analyze content with place names or photo GPS to see pins here.";

  const clear = (
    <button type="button" className="gm-link" onClick={resetFilters}>
      <RotateCcw size={16} />
      Reset filters
    </button>
  );
  return (
    <>
      <section
        className="gm-panel"
        aria-label="Location explorer"
        aria-busy={busy}
      >
        {(selectableIds.length > 0 || activeReport) && (
          <div className="gm-picker">
            <label>
              Selected analysis
              <select
                aria-label="Select analysis for geographical view"
                value={requestedId || activeReport?.analysis_id || ""}
                onChange={(e) => {
                  resetFilters();
                  setSearchParams({ analysisId: e.target.value });
                }}
              >
                {!activeReport &&
                  !selectableIds.some(([id]) => id === requestedId) && (
                    <option disabled value={requestedId}>
                      {busy ? "Loading analysis…" : "Choose an analysis"}
                    </option>
                  )}
                {selectableIds.map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            {activeReport && (
              <Link
                className="gm-link"
                to={`/results/${encodeURIComponent(activeReport.analysis_id)}`}
              >
                Open full report <ArrowUpRight size={17} />
              </Link>
            )}
          </div>
        )}
        {listError && activeReport && (
          <ErrorAlert
            title="Couldn’t load other analyses"
            error={listError}
            onRetry={() => retry((n) => n + 1)}
          />
        )}
        {canFilter && (
          <div className="gm-filters">
            <label className="gm-search">
              <span className="sr-only">Search locations</span>
              <Search size={17} aria-hidden="true" />
              <input
                type="search"
                aria-label="Search locations"
                value={locationSearch}
                onChange={(e) => {
                  setSelectedLocationIdx(null);
                  setLocationSearch(e.target.value);
                }}
                placeholder="Search places or mentions"
              />
            </label>

            <select
              aria-label="Filter locations by source"
              value={provenanceFilter}
              onChange={(e) => {
                setSelectedLocationIdx(null);
                setProvenanceFilter(
                  e.target.value as LocationProvenance | "all",
                );
              }}
            >
              <option value="all">All sources</option>
              <option value="user_text">Text</option>
              <option value="ocr_text">OCR</option>
              <option value="exif_gps">Photo GPS</option>
            </select>

            <select
              aria-label="Filter locations by country"
              value={countryFilter}
              onChange={(e) => {
                setSelectedLocationIdx(null);
                setCountryFilter(e.target.value);
              }}
            >
              <option value="all">All countries</option>
              {countryOptions.map(([code, name]) => (
                <option key={code} value={code}>
                  {name} ({code})
                </option>
              ))}
            </select>

            <select
              aria-label="Filter locations by entity type"
              value={entityTypeFilter}
              onChange={(e) => {
                setSelectedLocationIdx(null);
                setEntityTypeFilter(
                  e.target.value as LocationEntityType | "all",
                );
              }}
            >
              <option value="all">All entity types</option>
              <option value="GPE">GPE (City / Country)</option>
              <option value="LOC">LOC (Region / Feature)</option>
              <option value="FAC">FAC (Facility)</option>
              <option value="EXIF_GPS">EXIF GPS</option>
            </select>
            {hasActiveFilters && resolvedLocations.length > 0 && clear}
          </div>
        )}
        {geo?.coordinate_conflict_detected && (
          <ErrorAlert
            title="Coordinate conflict detected"
            message={
              geo.conflict_summary ??
              "Photo GPS coordinates conflict with place mentions in text."
            }
          />
        )}
        {busy ? (
          <LoadingState title="Loading locations" />
        ) : resolvedLocations.length === 0 ? (
          <>
            <div className="gm-notice" role={failure ? "alert" : "status"}>
              <span className="gm-symbol">
                <MapPinOff size={23} aria-hidden="true" />
              </span>
              <div>
                <h2>{emptyTitle}</h2>
                <p>{emptyText}</p>
              </div>
              {failure && !missing ? (
                <button
                  type="button"
                  className="gm-outline"
                  onClick={() => retry((n) => n + 1)}
                >
                  <RotateCcw size={16} />
                  Retry
                </button>
              ) : hasActiveFilters ? (
                clear
              ) : (
                <Link to="/history" className="gm-outline">
                  <History size={17} />
                  Browse history <ArrowRight size={16} />
                </Link>
              )}
            </div>
            <WorldMap />
          </>
        ) : (
          <>
            <div ref={mapSectionRef}>
              <BaseMapViewport
                locations={resolvedLocations}
                selectedIndex={selectedLocationIdx}
                onSelectLocation={setSelectedLocationIdx}
                onResetSelection={() => setSelectedLocationIdx(null)}
                analysisContext={analysisContext}
                backgroundLayer={<CountryLayer />}
                showReportFooter={false}
              />
            </div>
            <div className="gm-legend">
              <span>
                <i />
                Text
              </span>
              <span>
                <i />
                OCR
              </span>
              <span>
                <i />
                Photo GPS
              </span>
            </div>
          </>
        )}
      </section>
      {activeReport && (
        <section className="gm-panel gm-report">
          <div className="gm-section-heading">
            <h2>Report details</h2>
            <RiskTierBadge tier={analysisContext?.riskTier ?? null} />
          </div>
          <div className="gm-meta">
            <span>
              {activeReport.input_type} · {activeReport.status}
            </span>
            <time dateTime={activeReport.created_at}>
              {formatTimestamp(activeReport.created_at)}
            </time>
            {geo && <span>Geolocation · {formatModuleStatus(geo.status)}</span>}
            <span>{analysisContext?.assessmentLabel}</span>
            <span>
              Credibility{" "}
              <strong>
                {credibilityScore !== null
                  ? formatScorePercent(credibilityScore)
                  : "Unavailable"}
              </strong>
            </span>
          </div>
          {activeReport.final_result?.summary && (
            <p>{activeReport.final_result.summary}</p>
          )}
          <dl>
            <div>
              <dt>Resolved places</dt>
              <dd>{resolvedLocations.length}</dd>
            </div>
            <div>
              <dt>Unresolved mentions</dt>
              <dd>{unresolvedMentions.length}</dd>
            </div>
            <div>
              <dt>Photo GPS</dt>
              <dd>{!geo ? "—" : geo.exif_gps_present ? "Present" : "None"}</dd>
            </div>
            <div>
              <dt>Coordinate conflict</dt>
              <dd>
                {!geo
                  ? "—"
                  : geo.coordinate_conflict_detected
                    ? "Detected"
                    : "None"}
              </dd>
            </div>
          </dl>
        </section>
      )}
      {resolvedLocations.length > 0 && (
        <section className="gm-panel gm-places">
          <h2>Resolved locations</h2>
          <ul>
            {resolvedLocations.map((loc, idx) => {
              const { cityOrPlace, countryLabel } =
                formatLocationHierarchy(loc);
              const focused = selectedLocationIdx === idx;
              return (
                <li key={`${loc.resolved_name}-${idx}`}>
                  <div>
                    <h3>
                      {cityOrPlace}{" "}
                      {countryLabel && (
                        <span>
                          {countryLabel}
                          {loc.country_code && ` (${loc.country_code})`}
                        </span>
                      )}
                    </h3>
                    <p>
                      “{loc.surface_form}” ·{" "}
                      {formatLocationProvenance(loc.provenance)} ·{" "}
                      {loc.entity_type}
                      {loc.admin_level && ` · ${loc.admin_level}`} ·{" "}
                      {loc.provider}
                    </p>
                    {loc.context_snippet && (
                      <blockquote>“{loc.context_snippet}”</blockquote>
                    )}
                    {loc.ambiguity_note && (
                      <p className="gm-warning">{loc.ambiguity_note}</p>
                    )}
                  </div>
                  <div className="gm-coordinates">
                    <span>
                      {loc.latitude.toFixed(3)}, {loc.longitude.toFixed(3)}
                    </span>
                    <span>{formatScorePercent(loc.confidence)} confidence</span>
                    <button
                      type="button"
                      className="gm-link"
                      aria-pressed={focused}
                      onClick={() => focusLocationPin(idx)}
                    >
                      <MapPin size={16} />
                      {focused ? "Focused" : "Focus pin"}
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        </section>
      )}
      {unresolvedMentions.length > 0 && (
        <section className="gm-panel gm-places">
          <h2>Unresolved mentions</h2>
          <ul>
            {unresolvedMentions.map((u, idx) => (
              <li key={`${u.surface_form}-${idx}`}>
                <div>
                  <h3>{u.surface_form}</h3>
                  <p>
                    {u.entity_type} · {formatLocationProvenance(u.provenance)}
                  </p>
                </div>
                <span className="gm-reason">
                  <ScanLine size={16} />
                  {u.reason.replaceAll("_", " ")}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}
