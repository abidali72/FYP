import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../src/App";
import { AppProviders } from "../src/app/providers";
import { BaseMapViewport } from "../src/components/map/BaseMapViewport";
import { clusterMapLocations } from "../src/components/map/mapClustering";
import * as analysisService from "../src/services/analysisService";
import * as healthService from "../src/services/healthService";
import {
  DEFAULT_AI_DISCLAIMER,
  SCHEMA_VERSION,
  type AnalysisHistory,
  type AnalysisResponse,
} from "../src/types";

function makeGeoReport(id: string, withLocations = true): AnalysisResponse {
  return {
    schema_version: SCHEMA_VERSION,
    analysis_id: id,
    input_type: "image",
    status: "completed",
    results: {
      nlp: null,
      vision: null,
      ocr: null,
      geolocation: {
        schema_version: SCHEMA_VERSION,
        status: withLocations ? "success" : "missing_results",
        status_reason: withLocations ? null : "No location mentions found.",
        confidence: withLocations ? 0.89 : null,
        confidence_level: withLocations ? "high" : null,
        model_meta: null,
        sub_models: [],
        warnings: [],
        error: null,
        processing_ms: 25,
        locations: withLocations
          ? [
              {
                surface_form: "Geneva",
                resolved_name: "Geneva, Switzerland",
                entity_type: "GPE",
                provenance: "user_text",
                latitude: 46.2044,
                longitude: 6.1432,
                country_code: "CH",
                admin_level: "city",
                provider: "geonamescache",
                confidence: 0.94,
                context_snippet: "Officials in Geneva confirmed maintenance.",
                ambiguity_note: null,
              },
              {
                surface_form: "Springfield",
                resolved_name: "Springfield, Illinois, United States",
                entity_type: "GPE",
                provenance: "ocr_text",
                latitude: 39.7817,
                longitude: -89.6501,
                country_code: "US",
                admin_level: "state_capital",
                provider: "nominatim",
                confidence: 0.44,
                context_snippet: "PROTESTS IN SPRINGFIELD",
                ambiguity_note:
                  "Multiple US cities named Springfield; matched highest population prior.",
              },
            ]
          : [],
        unresolved_mentions: withLocations
          ? [
              {
                surface_form: "Atlantis",
                entity_type: "LOC",
                provenance: "user_text",
                reason: "no_match",
              },
            ]
          : [],
        exif_gps_present: false,
        coordinate_conflict_detected: false,
        conflict_summary: null,
      },
    },
    final_result: {
      schema_version: SCHEMA_VERSION,
      status: "success",
      status_reason: null,
      confidence: 0.85,
      confidence_level: "high",
      model_meta: null,
      sub_models: [],
      warnings: [],
      error: null,
      processing_ms: 5,
      overall_risk_score: 0.25,
      risk_tier: "low",
      assessment_label: "higher_credibility_indicators",
      summary: "Low linguistic and visual risk indicators.",
      disclaimer: DEFAULT_AI_DISCLAIMER,
      cross_modal: null,
      contributions: [
        {
          modality: "nlp",
          module_status: "success",
          included_in_score: true,
          raw_risk_score: 0.25,
          base_weight: 1,
          normalized_weight: 1,
          rationale: "Primary signal.",
        },
      ],
      evaluated_modalities: ["nlp", "geolocation"],
      unavailable_modalities: [],
      key_findings: [],
    },
    created_at: "2026-11-28T10:00:00Z",
    completed_at: "2026-11-28T10:00:01Z",
    processing_ms: 110,
    cached: false,
    content_sha256: null,
    error: null,
  };
}

describe("Leaflet geographical map and analysis history features", () => {
  beforeEach(() => {
    vi.spyOn(healthService, "fetchHealthStatus").mockResolvedValue({
      status: "ok",
      service: "multimodal-misinfo-api",
      version: "0.1.0",
      environment: "test",
    });
    vi.spyOn(healthService, "fetchReadinessStatus").mockResolvedValue({
      status: "ready",
      checks: {
        database: "connected",
        database_latency_ms: 2.5,
        model_registry: "loaded",
      },
      models_registered: 0,
      timestamp: "2026-11-28T12:00:00Z",
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("displays map markers, city/country labels, analysis context, filtering, and non-origin disclaimer", async () => {
    const reportId = "77777777-1111-4111-8111-111111111111";
    vi.spyOn(analysisService, "listAnalyses").mockResolvedValue({
      schema_version: SCHEMA_VERSION,
      items: [
        {
          analysis_id: reportId,
          input_type: "image",
          status: "completed",
          risk_tier: "low",
          overall_risk_score: 0.25,
          confidence: 0.85,
          title_or_snippet: "Geneva and Springfield claim",
          location_count: 2,
          created_at: "2026-11-28T10:00:00Z",
          completed_at: "2026-11-28T10:00:01Z",
        },
      ],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
      has_next: false,
    });
    vi.spyOn(analysisService, "getAnalysis").mockResolvedValue(
      makeGeoReport(reportId, true),
    );

    render(
      <AppProviders>
        <MemoryRouter initialEntries={[`/map?analysisId=${reportId}`]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(
      () => {
        expect(screen.getByText("Geneva, Switzerland")).toBeInTheDocument();
      },
      { timeout: 5000 },
    );

    const renderedPins = document.querySelectorAll(".sentilliq-map-pin svg");
    expect(renderedPins.length).toBe(2);

    // Mandatory disclaimer explaining markers represent mentioned/metadata locations
    expect(
      screen.getByText(
        /Markers show places mentioned in the content, not where it came from/i,
      ),
    ).toBeInTheDocument();

    // City & country labels, marker strip, and analysis context
    expect(
      screen.getByRole("list", { name: "Map marker locations" }),
    ).toBeInTheDocument();
    expect(screen.getByText(/Geneva, Switzerland/)).toBeInTheDocument();
    expect(
      screen.getByText(/Springfield, Illinois, United States/),
    ).toBeInTheDocument();
    expect(screen.getByText("75.0%")).toBeInTheDocument();
    expect(screen.getByText(/Atlantis/)).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Open full report/i }),
    ).toBeInTheDocument();

    // Filter by country (CH) -> hides Springfield, US
    fireEvent.change(screen.getByLabelText("Filter locations by country"), {
      target: { value: "CH" },
    });
    expect(
      screen.queryByText(/Springfield, Illinois, United States/),
    ).not.toBeInTheDocument();
    expect(screen.getByText("Geneva, Switzerland")).toBeInTheDocument();

    // Filter by search that matches nothing -> shows filtered empty state & Reset filters
    fireEvent.change(screen.getByLabelText("Search locations"), {
      target: { value: "NonexistentCity" },
    });
    expect(
      screen.getByText("No coordinates match active filters"),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getAllByRole("button", { name: /Reset filters/i })[0],
    );
    expect(
      screen.getByText(/Springfield, Illinois, United States/),
    ).toBeInTheDocument();
  });

  it("clears stale pins and report links when switching to a missing analysis", async () => {
    const first = "11111111-aaaa-4aaa-8aaa-111111111111";
    const missing = "22222222-aaaa-4aaa-8aaa-222222222222";
    vi.spyOn(analysisService, "listAnalyses").mockResolvedValue({
      schema_version: SCHEMA_VERSION,
      page: 1,
      page_size: 20,
      total: 2,
      total_pages: 1,
      has_next: false,
      items: [first, missing].map((analysis_id) => ({
        analysis_id,
        input_type: "image",
        status: "completed",
        risk_tier: "low",
        overall_risk_score: 0.25,
        confidence: 0.85,
        title_or_snippet: analysis_id,
        location_count: 2,
        created_at: "2026-11-28T10:00:00Z",
        completed_at: "2026-11-28T10:00:01Z",
      })),
    });
    vi.spyOn(analysisService, "getAnalysis")
      .mockResolvedValueOnce(makeGeoReport(first))
      .mockRejectedValue({
        isAxiosError: true,
        response: {
          status: 404,
          data: { error: { code: "ANALYSIS_NOT_FOUND", message: "Not found" } },
        },
      });
    render(
      <AppProviders>
        <MemoryRouter initialEntries={[`/map?analysisId=${first}`]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );
    await screen.findByText("Geneva, Switzerland");
    fireEvent.change(
      screen.getByLabelText("Select analysis for geographical view"),
      { target: { value: missing } },
    );
    expect(await screen.findByText("Report unavailable")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Browse history" }),
    ).toHaveAttribute("href", "/history");
    expect(screen.queryByText("Geneva, Switzerland")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("link", { name: "Open full report" }),
    ).not.toBeInTheDocument();
    expect(document.querySelectorAll(".sentilliq-map-pin")).toHaveLength(0);
    expect(
      screen.getByRole("region", { name: "World map" }),
    ).toBeInTheDocument();
  });

  it("renders empty map state when geolocation returns zero coordinates", async () => {
    const emptyGeoId = "88888888-2222-4222-8222-222222222222";
    vi.spyOn(analysisService, "listAnalyses").mockResolvedValue({
      schema_version: SCHEMA_VERSION,
      items: [],
      total: 0,
      page: 1,
      page_size: 20,
      total_pages: 0,
      has_next: false,
    });
    vi.spyOn(analysisService, "getAnalysis").mockResolvedValue(
      makeGeoReport(emptyGeoId, false),
    );

    render(
      <AppProviders>
        <MemoryRouter initialEntries={[`/map?analysisId=${emptyGeoId}`]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(screen.getByText("No coordinates to display")).toBeInTheDocument();
    });
    expect(
      screen.getByText(/No coordinates found for this analysis/i),
    ).toBeInTheDocument();
  });

  it("supports history assessments, pagination, cancelable delete confirmation, and filter clearing", async () => {
    const page1Id = "11111111-aaaa-4aaa-8aaa-111111111111";
    const page2Id = "22222222-bbbb-4bbb-8bbb-222222222222";

    const listSpy = vi
      .spyOn(analysisService, "listAnalyses")
      .mockImplementation(async (query): Promise<AnalysisHistory> => {
        if (query?.search === "nomatch") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 0,
            page: 1,
            page_size: 12,
            total_pages: 0,
            has_next: false,
          };
        }
        if (query?.page === 2) {
          return {
            schema_version: SCHEMA_VERSION,
            items: [
              {
                analysis_id: page2Id,
                input_type: "video",
                status: "partial",
                risk_tier: "high",
                overall_risk_score: 0.78,
                confidence: 0.81,
                title_or_snippet: "Page two suspicious clip",
                location_count: 1,
                created_at: "2026-11-27T09:00:00Z",
                completed_at: "2026-11-27T09:00:05Z",
              },
            ],
            total: 2,
            page: 2,
            page_size: 12,
            total_pages: 2,
            has_next: false,
          };
        }
        return {
          schema_version: SCHEMA_VERSION,
          items: [
            {
              analysis_id: page1Id,
              input_type: "text",
              status: "completed",
              risk_tier: "low",
              overall_risk_score: 0.18,
              confidence: 0.9,
              title_or_snippet: "Page one credible article",
              location_count: 2,
              created_at: "2026-11-28T10:00:00Z",
              completed_at: "2026-11-28T10:00:02Z",
            },
          ],
          total: 2,
          page: 1,
          page_size: 12,
          total_pages: 2,
          has_next: true,
        };
      });

    const deleteSpy = vi
      .spyOn(analysisService, "deleteAnalysis")
      .mockResolvedValue(undefined);

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/history"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(screen.getByText("Page one credible article")).toBeInTheDocument();
    });

    expect(screen.getByText("Higher credibility")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Grid view" }));
    expect(screen.getByRole("button", { name: "Grid view" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("link", { name: "View report" })).toHaveAttribute(
      "href",
      "/results/" + page1Id,
    );
    expect(screen.getByText("Page 1 of 2")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Map$/i })).toHaveAttribute(
      "href",
      `/map?analysisId=${page1Id}`,
    );

    // Clicking Delete opens confirmation dialog; Cancel aborts deletion
    fireEvent.click(
      screen.getByRole("button", { name: `Delete analysis ${page1Id}` }),
    );
    expect(screen.getByRole("alertdialog")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Cancel$/i }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(deleteSpy).not.toHaveBeenCalled();

    // Navigate to Page 2
    fireEvent.click(screen.getByRole("button", { name: /^Next$/i }));
    await waitFor(() => {
      expect(screen.getByText("Page two suspicious clip")).toBeInTheDocument();
    });
    expect(screen.getByText("Suspicious")).toBeInTheDocument();
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();

    // Confirm deletion on Page 2
    fireEvent.click(
      screen.getByRole("button", { name: `Delete analysis ${page2Id}` }),
    );
    fireEvent.click(screen.getByRole("button", { name: /Confirm delete/i }));

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith(page2Id);
    });

    // Search with no matches displays Clear filters empty state
    fireEvent.change(screen.getByPlaceholderText("Search"), {
      target: { value: "nomatch" },
    });
    await waitFor(() => {
      expect(screen.getByText("No matching analyses")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(
      await screen.findByText("Page one credible article"),
    ).toBeInTheDocument();
    expect(screen.getByRole("searchbox")).toHaveValue("");
    expect(listSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ page: 1, search: undefined }),
      expect.anything(),
    );
  });

  it("clusters co-located map locations while preserving distant markers", () => {
    const nearbyAndDistant = [
      {
        surface_form: "Geneva",
        resolved_name: "Geneva, Switzerland",
        entity_type: "GPE" as const,
        provenance: "user_text" as const,
        latitude: 46.2044,
        longitude: 6.1432,
        country_code: "CH",
        admin_level: "city",
        provider: "geonamescache" as const,
        confidence: 0.94,
        context_snippet: "Geneva station",
        ambiguity_note: null,
      },
      {
        surface_form: "Carouge",
        resolved_name: "Carouge, Geneva, Switzerland",
        entity_type: "GPE" as const,
        provenance: "ocr_text" as const,
        latitude: 46.1822,
        longitude: 6.1391,
        country_code: "CH",
        admin_level: "city",
        provider: "nominatim" as const,
        confidence: 0.82,
        context_snippet: "Carouge tram stop",
        ambiguity_note: null,
      },
      {
        surface_form: "Zurich",
        resolved_name: "Zurich, Switzerland",
        entity_type: "GPE" as const,
        provenance: "user_text" as const,
        latitude: 47.3769,
        longitude: 8.5417,
        country_code: "CH",
        admin_level: "city",
        provider: "geonamescache" as const,
        confidence: 0.96,
        context_snippet: "Zurich main hub",
        ambiguity_note: null,
      },
    ];

    const clusters = clusterMapLocations(nearbyAndDistant);
    expect(clusters).toHaveLength(2);
    expect(clusters[0].indices).toEqual([0, 1]);
    expect(clusters[1].indices).toEqual([2]);

    render(
      <MemoryRouter>
        <BaseMapViewport locations={nearbyAndDistant} />
      </MemoryRouter>,
    );

    expect(screen.getByText("3 locations · 2 clusters")).toBeInTheDocument();
    const pins = Array.from(document.querySelectorAll(".sentilliq-map-pin"));
    expect(pins.length).toBe(2);
    expect(pins[0].textContent).toContain("2");

    fireEvent.click(screen.getByRole("button", { name: /Fit all pins/i }));
    expect(screen.getByText("3 locations · 2 clusters")).toBeInTheDocument();
  });
});
