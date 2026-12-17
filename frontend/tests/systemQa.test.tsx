import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import {
  AxiosError,
  AxiosHeaders,
  type AxiosAdapter,
  type AxiosResponse,
  type InternalAxiosRequestConfig,
} from "axios";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../src/App";
import { AppProviders } from "../src/app/providers";
import { ErrorBoundary } from "../src/components/ui";
import { AnalysisReportView } from "../src/features/results/AnalysisReportView";
import { httpClient } from "../src/services";
import * as analysisService from "../src/services/analysisService";
import * as healthService from "../src/services/healthService";
import {
  DEFAULT_AI_DISCLAIMER,
  SCHEMA_VERSION,
  type AnalysisResponse,
} from "../src/types";

function makeSampleResponse(
  id: string,
  overrides?: Partial<AnalysisResponse>,
): AnalysisResponse {
  return {
    schema_version: SCHEMA_VERSION,
    analysis_id: id,
    input_type: "image",
    status: "completed",
    results: {
      nlp: null,
      vision: {
        schema_version: SCHEMA_VERSION,
        status: "low_confidence",
        status_reason: "Baseline ELA + EXIF inspection.",
        confidence: 0.42,
        confidence_level: "low",
        model_meta: null,
        sub_models: [],
        warnings: [],
        error: null,
        processing_ms: 14,
        sampled_frame_count: 1,
        visual_risk_score: 0.35,
        ela: {
          status: "success",
          artifact_url: `/media/ela/${id}.png`,
          anomaly_score: 0.31,
          quality_factor: 90,
          summary: "ELA heatmap generated.",
        },
        exif: null,
        manipulation: null,
        deepfake: null,
      },
      ocr: null,
      geolocation: null,
    },
    final_result: {
      schema_version: SCHEMA_VERSION,
      status: "low_confidence",
      status_reason: null,
      confidence: 0.42,
      confidence_level: "low",
      model_meta: null,
      sub_models: [],
      warnings: [],
      error: null,
      processing_ms: 5,
      overall_risk_score: 0.35,
      risk_tier: "moderate",
      assessment_label: "needs_verification",
      summary: "Needs manual review.",
      disclaimer: DEFAULT_AI_DISCLAIMER,
      cross_modal: null,
      contributions: [],
      evaluated_modalities: ["vision"],
      unavailable_modalities: [],
      key_findings: [],
    },
    created_at: "2026-11-28T10:00:00Z",
    completed_at: "2026-11-28T10:00:01Z",
    processing_ms: 20,
    cached: false,
    content_sha256: null,
    error: null,
    ...overrides,
  };
}

describe("System QA & frontend security/resilience regression suite", () => {
  let originalAdapter: AxiosAdapter | typeof httpClient.defaults.adapter;

  beforeEach(() => {
    originalAdapter = httpClient.defaults.adapter;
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
        database_latency_ms: 2.0,
        model_registry: "loaded",
      },
      models_registered: 0,
      timestamp: "2026-11-28T12:00:00Z",
    });
  });

  afterEach(() => {
    httpClient.defaults.adapter = originalAdapter;
    vi.restoreAllMocks();
    document.documentElement.classList.remove("dark");
  });

  it("supports workspace navigation to history, the geography menu, skip link, and theme toggling", async () => {
    vi.spyOn(analysisService, "listAnalyses").mockResolvedValue({
      schema_version: SCHEMA_VERSION,
      items: [],
      total: 0,
      page: 1,
      page_size: 12,
      total_pages: 0,
      has_next: false,
    });

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/workspace"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(screen.getByText("No analyses yet")).toBeInTheDocument();
    });

    expect(
      screen.getByRole("link", { name: /Skip to main content/i }),
    ).toHaveAttribute("href", "#main-content");

    fireEvent.click(screen.getByRole("link", { name: "All history" }));
    expect(
      await screen.findByRole("heading", { name: /Analysis history/i }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /More/i }));
    fireEvent.click(screen.getByRole("link", { name: "Geography" }));
    expect(
      await screen.findByRole("heading", { name: /Location map/i }),
    ).toBeInTheDocument();
    const menu = screen.getByRole("button", { name: /More/i });
    expect(menu).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(menu);
    expect(screen.getByRole("link", { name: "Geography" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    fireEvent.keyDown(document, { key: "Escape" });
    expect(menu).toHaveAttribute("aria-expanded", "false");

    const darkBtn = screen.getByRole("button", { name: /Dark theme/i });
    fireEvent.click(darkBtn);
    expect(darkBtn).toHaveAttribute("aria-pressed", "true");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
  });

  it("validates image drag-and-drop, <16px onLoad dimension rejection, and in-flight cancel", async () => {
    vi.spyOn(analysisService, "listAnalyses").mockResolvedValue({
      schema_version: SCHEMA_VERSION,
      items: [],
      total: 0,
      page: 1,
      page_size: 12,
      total_pages: 0,
      has_next: false,
    });

    let capturedSignal: AbortSignal | undefined;
    vi.spyOn(analysisService, "analyzeImage").mockImplementation(
      (_params, signal) =>
        new Promise((_resolve, reject) => {
          capturedSignal = signal;
          signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }),
    );

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/analyze/image"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    const dropPrompt = await screen.findByText(
      /Drag and drop an image here, or choose a file/i,
    );
    const dropZone = dropPrompt.closest("div")!;

    // Empty file via drop -> rejected
    const emptyFile = new File([], "empty.png", { type: "image/png" });
    fireEvent.drop(dropZone, { dataTransfer: { files: [emptyFile] } });
    expect(screen.getByText("The selected file is empty.")).toBeInTheDocument();

    // Valid-MIME file whose loaded image dimensions fail 16x16 minimum -> disables submit
    const validFile = new File(["png"], "small.png", { type: "image/png" });
    fireEvent.drop(dropZone, { dataTransfer: { files: [validFile] } });
    const previewImg = screen.getByAltText("Preview of small.png");
    Object.defineProperty(previewImg, "naturalWidth", {
      value: 8,
      configurable: true,
    });
    Object.defineProperty(previewImg, "naturalHeight", {
      value: 8,
      configurable: true,
    });
    fireEvent.load(previewImg);

    expect(
      screen.getByText(/dimensions 8×8 px must be between 16 and 8192/i),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Analyze image/i }),
    ).toBeDisabled();

    // Replace with valid-sized image -> submit & cancel mid-flight
    const okFile = new File(["png"], "ok.png", { type: "image/png" });
    fireEvent.drop(dropZone, { dataTransfer: { files: [okFile] } });
    const submitBtn = screen.getByRole("button", { name: /Analyze image/i });
    expect(submitBtn).toBeEnabled();
    fireEvent.click(submitBtn);

    const cancelBtn = await screen.findByRole("button", { name: /^Cancel$/i });
    fireEvent.click(cancelBtn);
    await waitFor(() => {
      expect(capturedSignal?.aborted).toBe(true);
    });
  });

  it("renders safe /media/ela links and ignores unsafe artifact URLs", () => {
    const validId = "aaaaaaaa-1111-4111-8111-111111111111";
    const safeReport = makeSampleResponse(validId);

    const { rerender } = render(
      <MemoryRouter>
        <AnalysisReportView response={safeReport} />
      </MemoryRouter>,
    );

    const heatmapLink = screen.getByRole("link", { name: /View ELA heatmap/i });
    expect(heatmapLink).toHaveAttribute("href", `/media/ela/${validId}.png`);
    expect(heatmapLink).toHaveAttribute("target", "_blank");
    expect(heatmapLink).toHaveAttribute("rel", "noopener noreferrer");

    const unsafeReport = makeSampleResponse(validId);
    unsafeReport.results.vision!.ela!.artifact_url = "javascript:alert(1)";
    rerender(
      <MemoryRouter>
        <AnalysisReportView response={unsafeReport} />
      </MemoryRouter>,
    );
    expect(
      screen.queryByRole("link", { name: /View ELA heatmap/i }),
    ).not.toBeInTheDocument();
  });

  it("renders inline ELA toggle, safe video frame thumbnails, and media-news guidance", () => {
    const validId = "dddddddd-4444-4444-8444-444444444444";
    const videoReport = makeSampleResponse(validId, {
      input_type: "video",
    });
    videoReport.results.nlp = {
      schema_version: SCHEMA_VERSION,
      status: "success",
      status_reason: null,
      confidence: 0.85,
      confidence_level: "high",
      model_meta: null,
      sub_models: [],
      warnings: [],
      error: null,
      processing_ms: 12,
      alphabetic_token_count: 14,
      verdict: "potentially_reliable",
      predicted_label: "reliable",
      label_probabilities: { reliable: 0.85, fake: 0.15 },
      credibility: {
        risk_score: 0.15,
        risk_tier: "low",
        confidence: 0.85,
      },
      bias: null,
      sensationalism_score: 0.1,
      evidence_spans: [],
      entities: [],
    };
    videoReport.results.vision!.visual_risk_score = 0.91;
    videoReport.results.vision!.manipulation = {
      status: "success",
      manipulation_score: 0.91,
      risk_tier: "high",
      confidence: 0.82,
      is_synthetic_suspected: true,
    };
    videoReport.results.vision!.flagged_frames = [
      {
        frame_index: 2,
        timestamp_seconds: 2.0,
        deepfake_score: 0.91,
        thumbnail_url: `/media/frames/${validId}/clip_frame_2.png`,
      },
      {
        frame_index: 5,
        timestamp_seconds: 5.0,
        deepfake_score: 0.84,
        thumbnail_url: "https://evil.example/frame.png",
      },
    ];

    render(
      <MemoryRouter>
        <AnalysisReportView response={videoReport} />
      </MemoryRouter>,
    );

    expect(
      screen.getByText(/Likely AI-generated or manipulated video/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Neutral wording != real media/i),
    ).toBeInTheDocument();

    const safeThumb = screen.getByRole("img", {
      name: /Flagged video frame 2 at 2\.0s/i,
    });
    expect(safeThumb).toHaveAttribute(
      "src",
      `/media/frames/${validId}/clip_frame_2.png`,
    );
    expect(
      screen.queryByRole("img", {
        name: /Flagged video frame 5 at 5\.0s/i,
      }),
    ).not.toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: /Preview ELA heatmap inline/i }),
    );
    expect(
      screen.getByRole("img", {
        name: /Error Level Analysis heatmap/i,
      }),
    ).toHaveAttribute("src", `/media/ela/${validId}.png`);
  });

  it("clears stale report header on route change to missing report and handles 503 retries", async () => {
    const validId = "bbbbbbbb-2222-4222-8222-222222222222";
    const failingId = "cccccccc-3333-4333-8333-333333333333";
    const validReport = makeSampleResponse(validId);
    let failAttempts = 0;

    httpClient.defaults.adapter = async (
      config: InternalAxiosRequestConfig,
    ): Promise<AxiosResponse> => {
      if (config.url === `/analyses/${validId}`) {
        return {
          data: validReport,
          status: 200,
          statusText: "OK",
          headers: new AxiosHeaders(),
          config,
        };
      }
      if (config.url === `/analyses/${failingId}`) {
        failAttempts += 1;
        if (failAttempts === 1) {
          throw new AxiosError(
            "Database operation failed.",
            "ERR_BAD_RESPONSE",
            config,
            undefined,
            {
              status: 503,
              statusText: "Service Unavailable",
              headers: new AxiosHeaders({ "X-Request-ID": "qa-503" }),
              config,
              data: {
                schema_version: SCHEMA_VERSION,
                error: {
                  code: "DATABASE_ERROR",
                  message: "Database operation failed.",
                  retryable: true,
                  details: null,
                },
                issues: [],
                request_id: "qa-503",
                analysis_id: failingId,
                timestamp: "2026-11-28T12:00:00Z",
              },
            },
          );
        }
        return {
          data: makeSampleResponse(failingId),
          status: 200,
          statusText: "OK",
          headers: new AxiosHeaders(),
          config,
        };
      }
      if (config.url === "/analyses") {
        return {
          data: {
            schema_version: SCHEMA_VERSION,
            items: [
              {
                analysis_id: validId,
                input_type: "image",
                status: "completed",
                risk_tier: "moderate",
                overall_risk_score: 0.35,
                confidence: 0.42,
                title_or_snippet: "Valid image report",
                location_count: 0,
                created_at: "2026-11-28T10:00:00Z",
                completed_at: "2026-11-28T10:00:01Z",
              },
              {
                analysis_id: failingId,
                input_type: "image",
                status: "completed",
                risk_tier: "moderate",
                overall_risk_score: 0.35,
                confidence: 0.42,
                title_or_snippet: "Failing image report",
                location_count: 0,
                created_at: "2026-11-28T10:01:00Z",
                completed_at: "2026-11-28T10:01:01Z",
              },
            ],
            total: 2,
            page: 1,
            page_size: 10,
            total_pages: 1,
            has_next: false,
          },
          status: 200,
          statusText: "OK",
          headers: new AxiosHeaders(),
          config,
        };
      }
      throw new Error(`Unexpected request: ${config.url}`);
    };

    render(
      <AppProviders>
        <MemoryRouter initialEntries={[`/results/${validId}`]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: `Delete report ${validId}` }),
      ).toBeInTheDocument();
      expect(
        screen.getByRole("option", { name: /Failing image report/i }),
      ).toBeInTheDocument();
    });

    // Switch within the same mounted AnalysisResultsPage to failingId -> must clear validId controls & show 503 error
    fireEvent.change(screen.getByLabelText("Switch saved analysis report"), {
      target: { value: failingId },
    });

    await waitFor(() => {
      expect(screen.getByText(/DATABASE_ERROR/)).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: `Delete report ${validId}` }),
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Try again/i }));
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: `Delete report ${failingId}` }),
      ).toBeInTheDocument();
    });

    // Verify ErrorBoundary catches a component crash and recovers on Try again
    const crashErrSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    let shouldCrash = true;
    function FlakyWidget() {
      if (shouldCrash) {
        throw new Error("Simulated render crash");
      }
      return <p>Recovered widget</p>;
    }
    render(
      <ErrorBoundary fallbackTitle="Widget crashed">
        <FlakyWidget />
      </ErrorBoundary>,
    );
    expect(screen.getByText("Widget crashed")).toBeInTheDocument();
    shouldCrash = false;
    fireEvent.click(screen.getByRole("button", { name: /Try again/i }));
    expect(screen.getByText("Recovered widget")).toBeInTheDocument();
    crashErrSpy.mockRestore();
  });
});
