import {
  divIcon,
  latLngBounds,
  type DivIcon,
  type Marker as LeafletMarker,
} from "leaflet";
import { Info, MapPin } from "lucide-react";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
  type ReactNode,
} from "react";
import {
  MapContainer,
  Marker,
  Pane,
  Popup,
  TileLayer,
  Tooltip,
  useMap,
} from "react-leaflet";
import { Link } from "react-router-dom";
import type {
  AnalysisStatus,
  InputType,
  LocationProvenance,
  ResolvedLocation,
  RiskTier,
} from "../../types";
import {
  cn,
  formatLocationHierarchy,
  formatLocationProvenance,
  formatScorePercent,
  isValidCoordinatePair,
} from "../../utils";
import { Badge, Card, RiskTierBadge } from "../ui";
import { clusterMapLocations } from "./mapClustering";

const MARKER_COLORS: Record<LocationProvenance, string> = {
  user_text: "#1d4ed8",
  ocr_text: "#d97706",
  exif_gps: "#047857",
};

function createPinIcon(color: string, isSelected: boolean): DivIcon {
  const width = isSelected ? 36 : 30;
  const height = isSelected ? 48 : 40;
  const selectionRing = isSelected
    ? `<circle cx="15" cy="14" r="13.5" fill="none" stroke="#0f172a" stroke-width="2.2"/><circle cx="15" cy="14" r="11.5" fill="none" stroke="#ffffff" stroke-width="1.5"/>`
    : "";

  return divIcon({
    className: "sentilliq-map-pin",
    html: `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 30 40" style="filter:drop-shadow(0 3px 4px rgba(15,23,42,0.38))">${selectionRing}<path d="M15 2C8.373 2 3 7.373 3 14c0 8.55 12 24 12 24s12-15.45 12-24C27 7.373 21.627 2 15 2z" fill="${color}" stroke="#ffffff" stroke-width="2.2"/><circle cx="15" cy="14" r="4.5" fill="#ffffff"/></svg>`,
    iconSize: [width, height],
    iconAnchor: isSelected ? [18, 46] : [15, 38],
    popupAnchor: isSelected ? [0, -44] : [0, -36],
    tooltipAnchor: isSelected ? [0, -44] : [0, -36],
  });
}

function createClusterPinIcon(
  count: number,
  color: string,
  isSelected: boolean,
): DivIcon {
  const width = isSelected ? 42 : 36;
  const height = isSelected ? 50 : 44;
  const selectionRing = isSelected
    ? `<circle cx="18" cy="16" r="15.5" fill="none" stroke="#0f172a" stroke-width="2.2"/><circle cx="18" cy="16" r="13.2" fill="none" stroke="#ffffff" stroke-width="1.5"/>`
    : "";

  return divIcon({
    className: "sentilliq-map-pin",
    html: `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 36 44" style="filter:drop-shadow(0 3px 5px rgba(15,23,42,0.42))">${selectionRing}<path d="M18 3C10.82 3 5 8.82 5 16c0 9.6 13 25 13 25s13-15.4 13-25C31 8.82 25.18 3 18 3z" fill="${color}" stroke="#ffffff" stroke-width="2.4"/><text x="18" y="20" text-anchor="middle" fill="#ffffff" font-family="system-ui,-apple-system,sans-serif" font-size="12" font-weight="700">${count}</text></svg>`,
    iconSize: [width, height],
    iconAnchor: isSelected ? [21, 47] : [18, 41],
    popupAnchor: isSelected ? [0, -45] : [0, -39],
    tooltipAnchor: isSelected ? [0, -45] : [0, -39],
  });
}

export interface MapAnalysisContext {
  analysisId: string;
  inputType: InputType;
  status: AnalysisStatus;
  assessmentLabel: string;
  riskTier: RiskTier | null;
  credibilityScore: number | null;
}

export interface BaseMapViewportProps {
  locations?: ResolvedLocation[];
  selectedIndex?: number | null;
  onSelectLocation?: (index: number) => void;
  onResetSelection?: () => void;
  analysisContext?: MapAnalysisContext | null;
  backgroundLayer?: ReactNode;
  showReportFooter?: boolean;
  emptyTitle?: string;
  emptyDescription?: string;
  emptyAction?: ReactNode;
}

function MapViewportSync({
  locations,
  locationsKey,
  selectedIndex,
  fitTrigger,
  markerRefs,
}: {
  locations: ResolvedLocation[];
  locationsKey: string;
  selectedIndex: number | null;
  fitTrigger: number;
  markerRefs: MutableRefObject<Map<number, LeafletMarker>>;
}) {
  const map = useMap();

  useEffect(() => {
    function fitLocations() {
      if (locations.length === 0) {
        return;
      }
      try {
        map.invalidateSize({ animate: false });
        const size = map.getSize();
        if (size.x <= 0 || size.y <= 0) {
          return;
        }

        if (selectedIndex !== null && locations[selectedIndex]) {
          const target = locations[selectedIndex];
          map.setView(
            [target.latitude, target.longitude],
            Math.max(map.getZoom(), 6),
            { animate: false },
          );
          try {
            markerRefs.current.get(selectedIndex)?.openPopup();
          } catch {
            // Ignore popup errors in non-visual environments.
          }
          return;
        }

        map.closePopup();
        if (locations.length === 1) {
          map.setView([locations[0].latitude, locations[0].longitude], 5, {
            animate: false,
          });
          return;
        }

        const bounds = latLngBounds(
          locations.map(
            (loc) => [loc.latitude, loc.longitude] as [number, number],
          ),
        );
        map.fitBounds(bounds, {
          padding: [48, 48],
          maxZoom: 8,
          animate: false,
        });
      } catch {
        // Ignore viewport sizing errors in headless/zero-size DOM environments.
      }
    }
    fitLocations();
    if (typeof ResizeObserver === "undefined") return;
    const container = map.getContainer();
    let width = container.clientWidth;
    let height = container.clientHeight;
    const observer = new ResizeObserver(() => {
      if (width === container.clientWidth && height === container.clientHeight)
        return;
      width = container.clientWidth;
      height = container.clientHeight;
      fitLocations();
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [fitTrigger, locations, locationsKey, map, markerRefs, selectedIndex]);

  return null;
}

export function BaseMapViewport({
  locations = [],
  selectedIndex = null,
  onSelectLocation,
  onResetSelection,
  analysisContext = null,
  backgroundLayer,
  showReportFooter = true,
  emptyTitle = "No coordinates to display",
  emptyDescription = "No locations found for this selection.",
  emptyAction,
}: BaseMapViewportProps) {
  const markerRefs = useRef<Map<number, LeafletMarker>>(new Map());
  const [fitTrigger, setFitTrigger] = useState(0);

  const validLocations = useMemo(
    () =>
      locations.filter((loc) =>
        isValidCoordinatePair(loc.latitude, loc.longitude),
      ),
    [locations],
  );
  const locationsKey = useMemo(
    () =>
      validLocations
        .map((l) => `${l.latitude.toFixed(5)},${l.longitude.toFixed(5)}`)
        .join("|"),
    [validLocations],
  );
  const locationClusters = useMemo(
    () => clusterMapLocations(validLocations),
    [validLocations],
  );
  const multiMarkerClusters = locationClusters.filter(
    (cluster) => cluster.indices.length > 1,
  );

  const center: [number, number] =
    validLocations.length > 0
      ? [validLocations[0].latitude, validLocations[0].longitude]
      : [20, 0];
  const zoom = validLocations.length > 0 ? 4 : 2;

  return (
    <Card padding="none" className="map-viewport overflow-hidden">
      <div className="map-viewport-header flex flex-wrap items-start justify-between gap-3 border-b border-border-subtle px-5 py-3.5">
        <div>
          <h3 className="text-sm font-semibold text-ink">Locations</h3>
          <p className="mt-0.5 font-mono text-xs tabular-nums text-ink-muted">
            {validLocations.length > 0
              ? `${validLocations.length} ${validLocations.length === 1 ? "location" : "locations"}${
                  multiMarkerClusters.length > 0
                    ? ` · ${locationClusters.length} ${locationClusters.length === 1 ? "cluster" : "clusters"}`
                    : ""
                }`
              : "No coordinates"}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {validLocations.length > 1 && (
            <button
              type="button"
              onClick={() => {
                onResetSelection?.();
                setFitTrigger((n) => n + 1);
              }}
              className="rounded-md border border-border-subtle bg-surface px-2.5 py-1 text-[11px] font-medium text-ink-secondary transition-colors hover:bg-elevated hover:text-ink"
            >
              Fit all pins
            </button>
          )}
          <p className="inline-flex items-center gap-1.5 rounded-md border border-border-subtle bg-elevated/60 px-2.5 py-1 text-[11px] text-ink-secondary">
            <Info
              className="h-3.5 w-3.5 shrink-0 text-accent"
              aria-hidden="true"
            />
            <span>
              Markers show places mentioned in the content, not where it came
              from.
            </span>
          </p>
        </div>
      </div>

      {validLocations.length === 0 ? (
        <div
          role="status"
          aria-live="polite"
          className="flex min-h-[16rem] flex-col items-center justify-center bg-elevated/35 px-6 py-10 text-center"
        >
          <MapPin className="h-6 w-6 text-ink-muted" aria-hidden="true" />
          <p className="mt-3 text-sm font-semibold text-ink">{emptyTitle}</p>
          <p className="mt-1 max-w-md text-xs leading-relaxed text-ink-muted">
            {emptyDescription}
          </p>
          {emptyAction && <div className="mt-4">{emptyAction}</div>}
        </div>
      ) : (
        <>
          <div className="leaflet-pane-contained h-96 w-full bg-elevated">
            <MapContainer
              center={center}
              zoom={zoom}
              minZoom={backgroundLayer ? 0 : 2}
              worldCopyJump
              scrollWheelZoom
              className="h-full w-full"
            >
              <MapViewportSync
                locations={validLocations}
                locationsKey={locationsKey}
                selectedIndex={selectedIndex}
                fitTrigger={fitTrigger}
                markerRefs={markerRefs}
              />
              {backgroundLayer && (
                <Pane name="country-outlines" style={{ zIndex: 180 }}>
                  {backgroundLayer}
                </Pane>
              )}
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              {locationClusters.map((cluster, clusterIdx) => {
                if (cluster.indices.length === 1) {
                  const idx = cluster.indices[0];
                  const loc = validLocations[idx];
                  const isSelected = selectedIndex === idx;
                  const { cityOrPlace, countryLabel, cityCountryLabel } =
                    formatLocationHierarchy(loc);

                  return (
                    <Marker
                      key={`${loc.resolved_name}-${loc.latitude}-${loc.longitude}-${idx}`}
                      position={[loc.latitude, loc.longitude]}
                      icon={createPinIcon(
                        MARKER_COLORS[loc.provenance],
                        isSelected,
                      )}
                      zIndexOffset={isSelected ? 1000 : 100}
                      ref={(instance) => {
                        if (instance) {
                          markerRefs.current.set(idx, instance);
                        } else {
                          markerRefs.current.delete(idx);
                        }
                      }}
                      eventHandlers={{
                        click: () => onSelectLocation?.(idx),
                      }}
                    >
                      <Tooltip direction="top" offset={[0, -8]}>
                        <div className="text-[11px]">
                          <p className="font-semibold">
                            {cityCountryLabel}
                            {loc.country_code ? ` (${loc.country_code})` : ""}
                          </p>
                          <p>{formatLocationProvenance(loc.provenance)}</p>
                        </div>
                      </Tooltip>
                      <Popup>
                        <div className="min-w-[200px] space-y-1.5 text-xs text-slate-800">
                          <div>
                            <p className="font-semibold text-slate-900">
                              {cityOrPlace}
                            </p>
                            {countryLabel && (
                              <p className="text-[11px] text-slate-600">
                                {countryLabel}
                                {loc.country_code
                                  ? ` · ${loc.country_code}`
                                  : ""}
                              </p>
                            )}
                          </div>

                          <div className="space-y-0.5 text-[11px] text-slate-600">
                            <p>
                              <span className="font-medium text-slate-800">
                                Mention:
                              </span>{" "}
                              {loc.surface_form}
                            </p>
                            <p>
                              <span className="font-medium text-slate-800">
                                Source:
                              </span>{" "}
                              {formatLocationProvenance(loc.provenance)} ·{" "}
                              {loc.entity_type}
                              {loc.admin_level ? ` (${loc.admin_level})` : ""}
                            </p>
                            <p className="font-mono tabular-nums">
                              {loc.latitude.toFixed(4)},{" "}
                              {loc.longitude.toFixed(4)} · {loc.provider} ·{" "}
                              {formatScorePercent(loc.confidence)}
                            </p>
                          </div>

                          {loc.context_snippet && (
                            <p className="rounded bg-slate-100 px-2 py-1 text-[11px] italic text-slate-700">
                              &ldquo;{loc.context_snippet}&rdquo;
                            </p>
                          )}

                          {loc.ambiguity_note && (
                            <p className="text-[11px] text-amber-700">
                              {loc.ambiguity_note}
                            </p>
                          )}

                          {analysisContext && (
                            <div className="space-y-1 border-t border-slate-200 pt-1.5 text-[11px]">
                              <p className="font-medium text-slate-800">
                                Analysis ({analysisContext.inputType}):{" "}
                                {analysisContext.assessmentLabel}
                              </p>
                              <p className="text-slate-600">
                                Credibility:{" "}
                                {analysisContext.credibilityScore !== null
                                  ? formatScorePercent(
                                      analysisContext.credibilityScore,
                                    )
                                  : "Unavailable"}
                              </p>
                              <Link
                                to={`/results/${encodeURIComponent(analysisContext.analysisId)}`}
                                className="inline-block font-medium text-blue-700 hover:underline"
                              >
                                Open full report
                              </Link>
                            </div>
                          )}

                          <p className="border-t border-slate-200 pt-1 text-[10px] text-slate-500">
                            Mentioned location
                          </p>
                        </div>
                      </Popup>
                    </Marker>
                  );
                }

                const primaryIdx = cluster.indices[0];
                const primaryLoc = validLocations[primaryIdx];
                const { cityCountryLabel } =
                  formatLocationHierarchy(primaryLoc);
                const hasSelectedMember =
                  selectedIndex !== null &&
                  cluster.indices.includes(selectedIndex);

                return (
                  <Marker
                    key={`cluster-${clusterIdx}-${cluster.indices.join("-")}`}
                    position={cluster.centroid}
                    icon={createClusterPinIcon(
                      cluster.indices.length,
                      MARKER_COLORS[primaryLoc.provenance],
                      hasSelectedMember,
                    )}
                    zIndexOffset={hasSelectedMember ? 1000 : 500}
                    ref={(instance) => {
                      for (const memberIdx of cluster.indices) {
                        if (instance) {
                          markerRefs.current.set(memberIdx, instance);
                        } else {
                          markerRefs.current.delete(memberIdx);
                        }
                      }
                    }}
                    eventHandlers={{
                      click: () => onSelectLocation?.(primaryIdx),
                    }}
                  >
                    <Tooltip direction="top" offset={[0, -10]}>
                      <div className="text-[11px]">
                        <p className="font-semibold">
                          {cluster.indices.length} mentions near{" "}
                          {cityCountryLabel}
                        </p>
                        <p>Click to inspect grouped mentions</p>
                      </div>
                    </Tooltip>
                    <Popup>
                      <div className="min-w-[220px] max-w-[280px] space-y-2 text-xs text-slate-800">
                        <div>
                          <p className="font-semibold text-slate-900">
                            Clustered locations ({cluster.indices.length})
                          </p>
                          <p className="text-[11px] text-slate-600">
                            Near {cityCountryLabel}
                          </p>
                        </div>
                        <ul className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                          {cluster.indices.map((memberIdx) => {
                            const member = validLocations[memberIdx];
                            const hierarchy = formatLocationHierarchy(member);
                            return (
                              <li
                                key={`cluster-member-${memberIdx}`}
                                className="rounded border border-slate-200 bg-slate-50 p-1.5 text-[11px]"
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="inline-flex items-center gap-1 font-medium text-slate-900">
                                    <span
                                      className="h-2 w-2 rounded-full"
                                      style={{
                                        backgroundColor:
                                          MARKER_COLORS[member.provenance],
                                      }}
                                      aria-hidden="true"
                                    />
                                    {hierarchy.cityOrPlace}
                                  </span>
                                  <span className="font-mono text-[10px] text-slate-600">
                                    {formatScorePercent(member.confidence)}
                                  </span>
                                </div>
                                <p className="mt-0.5 text-[10px] text-slate-600">
                                  {formatLocationProvenance(member.provenance)}{" "}
                                  · {member.surface_form}
                                </p>
                                {member.context_snippet && (
                                  <p className="mt-0.5 line-clamp-2 italic text-slate-700">
                                    &ldquo;{member.context_snippet}&rdquo;
                                  </p>
                                )}
                                {onSelectLocation && (
                                  <button
                                    type="button"
                                    onClick={() => onSelectLocation(memberIdx)}
                                    className="mt-1 font-medium text-blue-700 hover:underline"
                                  >
                                    Focus mention
                                  </button>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      </div>
                    </Popup>
                  </Marker>
                );
              })}
            </MapContainer>
          </div>

          <div className="map-viewport-footer border-t border-border-subtle px-4 py-3">
            <ul
              aria-label="Map marker locations"
              className="flex flex-wrap items-center gap-2"
            >
              {validLocations.map((loc, idx) => {
                const isSelected = selectedIndex === idx;
                const { cityCountryLabel } = formatLocationHierarchy(loc);
                return (
                  <li
                    key={`${loc.resolved_name}-${loc.latitude}-${loc.longitude}-pill-${idx}`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectLocation?.(idx)}
                      aria-pressed={isSelected}
                      className={cn(
                        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors",
                        isSelected
                          ? "border-accent bg-elevated text-ink ring-1 ring-accent/40"
                          : "border-border-subtle bg-surface text-ink-secondary hover:bg-elevated hover:text-ink",
                      )}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{
                          backgroundColor: MARKER_COLORS[loc.provenance],
                        }}
                        aria-hidden="true"
                      />
                      <span>{cityCountryLabel}</span>
                      {loc.country_code && (
                        <Badge
                          variant="outline"
                          className="px-1.5 py-0 text-[10px]"
                        >
                          {loc.country_code}
                        </Badge>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
            {analysisContext && showReportFooter && (
              <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-border-subtle pt-2 text-[11px] text-ink-muted">
                <span>Linked report:</span>
                <RiskTierBadge tier={analysisContext.riskTier} />
                <span className="capitalize">
                  {analysisContext.inputType} ·{" "}
                  {analysisContext.assessmentLabel}
                </span>
              </div>
            )}
          </div>
        </>
      )}
    </Card>
  );
}
