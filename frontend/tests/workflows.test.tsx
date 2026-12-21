import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import {
  AxiosError,
  AxiosHeaders,
  type AxiosAdapter,
  type AxiosResponse,
  type InternalAxiosRequestConfig,
} from "axios";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AppRoutes } from "../src/App";
import { AppProviders } from "../src/app/providers";
import { httpClient } from "../src/services";
import {
  DEFAULT_AI_DISCLAIMER,
  SCHEMA_VERSION,
  type AnalysisHistory,
  type AnalysisResponse,
  type ErrorResponse,
} from "../src/types";

function makeResponse(
  id: string,
  overrides?: Partial<AnalysisResponse>,
): AnalysisResponse {
  return {
    schema_version: SCHEMA_VERSION,
    analysis_id: id,
    input_type: "text",
    status: "partial",
    results: {
      nlp: {
        schema_version: SCHEMA_VERSION,
        status: "unavailable_model",
        status_reason: "NLP checkpoint not loaded in development mode.",
        confidence: null,
        confidence_level: null,
        model_meta: null,
        sub_models: [],
        warnings: [],
        error: null,
        processing_ms: 2,
        alphabetic_token_count: 18,
        verdict: null,
        predicted_label: null,
        label_probabilities: {},
        credibility: null,
        bias: null,
        sensationalism_score: null,
        evidence_spans: [],
        entities: [
          {
            text: "Geneva",
            label: "GPE",
            start_char: 13,
            end_char: 19,
            source: "user_text",
            is_geographic: true,
            location_entity_type: "GPE",
            confidence: 0.9,
          },
        ],
      },
      vision: null,
      ocr: null,
      geolocation: {
        schema_version: SCHEMA_VERSION,
        status: "success",
        status_reason: null,
        confidence: 0.92,
        confidence_level: "high",
        model_meta: null,
        sub_models: [],
        warnings: [],
        error: null,
        processing_ms: 15,
        locations: [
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
            confidence: 0.92,
            context_snippet: null,
            ambiguity_note: null,
          },
        ],
        unresolved_mentions: [],
        exif_gps_present: false,
        coordinate_conflict_detected: false,
        conflict_summary: null,
      },
    },
    final_result: {
      schema_version: SCHEMA_VERSION,
      status: "unavailable_model",
      status_reason: "No predictive module available.",
      confidence: null,
      confidence_level: null,
      model_meta: null,
      sub_models: [],
      warnings: ["NLP weights unavailable; score marked inconclusive."],
      error: null,
      processing_ms: 2,
      overall_risk_score: null,
      risk_tier: "inconclusive",
      assessment_label: "insufficient_evidence",
      summary: "Partial execution completed with geolocation only.",
      disclaimer: DEFAULT_AI_DISCLAIMER,
      cross_modal: null,
      contributions: [
        {
          modality: "nlp",
          module_status: "unavailable_model",
          included_in_score: false,
          raw_risk_score: null,
          base_weight: 0.5,
          normalized_weight: 0,
          rationale: "Excluded without penalty.",
        },
      ],
      evaluated_modalities: ["geolocation"],
      unavailable_modalities: ["nlp"],
      key_findings: [],
    },
    created_at: "2026-11-28T10:00:00Z",
    completed_at: "2026-11-28T10:00:01Z",
    processing_ms: 35,
    cached: false,
    content_sha256: null,
    error: null,
    ...overrides,
  };
}

function makeOk<T>(
  config: InternalAxiosRequestConfig,
  data: T,
  status = 200,
): AxiosResponse<T> {
  return {
    data,
    status,
    statusText: status === 204 ? "No Content" : "OK",
    headers: new AxiosHeaders({ "X-Request-ID": "wf-req-1" }),
    config,
  };
}

function makeHttpError(
  config: InternalAxiosRequestConfig,
  status: number,
  payload: ErrorResponse,
): AxiosError {
  return new AxiosError(
    payload.error.message,
    status >= 500 ? "ERR_BAD_RESPONSE" : "ERR_BAD_REQUEST",
    config,
    undefined,
    {
      status,
      statusText: "Error",
      headers: new AxiosHeaders({
        "X-Request-ID": payload.request_id ?? "wf-err-1",
      }),
      config,
      data: payload,
    },
  );
}

function defaultHealthHandler(
  config: InternalAxiosRequestConfig,
): AxiosResponse | null {
  if (config.url === "/health") {
    return makeOk(config, {
      status: "ok",
      service: "multimodal-misinfo-api",
      version: "0.1.0",
      environment: "test",
      timestamp: "2026-11-28T12:00:00Z",
    });
  }
  if (config.url === "/health/ready") {
    return makeOk(config, {
      status: "ready",
      checks: {
        database: "connected",
        database_latency_ms: 2.0,
        model_registry: "loaded",
      },
      models_registered: 0,
      timestamp: "2026-11-28T12:00:00Z",
    });
  }
  return null;
}

describe("End-to-end frontend workflows via Axios adapter", () => {
  let originalAdapter: AxiosAdapter | typeof httpClient.defaults.adapter;

  beforeEach(() => {
    originalAdapter = httpClient.defaults.adapter;
  });

  afterEach(() => {
    httpClient.defaults.adapter = originalAdapter;
  });

  it("handles text submission timeout, retry recovery, partial results, and 422 validation errors", async () => {
    let textAttempts = 0;
    const textId = "22222222-3333-4444-8555-666666666666";
    const storedReports = new Map<string, AnalysisResponse>();

    httpClient.defaults.adapter = async (config) => {
      const health = defaultHealthHandler(config);
      if (health) {
        return health;
      }

      if (config.url === "/analyze/text" && config.method === "post") {
        textAttempts += 1;
        if (textAttempts === 1) {
          throw new AxiosError(
            "timeout of 35000ms exceeded",
            "ECONNABORTED",
            config,
          );
        }
        if (textAttempts === 2) {
          throw makeHttpError(config, 422, {
            schema_version: SCHEMA_VERSION,
            error: {
              code: "TEXT_TOO_SHORT",
              message: "Submitted text must be at least 50 characters.",
              retryable: false,
              details: null,
            },
            issues: [
              {
                field: "body.text",
                message: "Minimum 50 characters required.",
                code: "string_too_short",
              },
            ],
            request_id: "req-text-422",
            analysis_id: null,
            timestamp: "2026-11-28T12:00:00Z",
          });
        }
        const report = makeResponse(textId);
        storedReports.set(textId, report);
        return makeOk(config, report);
      }

      if (config.url === `/analyses/${textId}` && config.method === "get") {
        return makeOk(config, storedReports.get(textId)!);
      }

      if (config.url === "/analyses") {
        return makeOk<AnalysisHistory>(config, {
          schema_version: SCHEMA_VERSION,
          items: [],
          total: 0,
          page: 1,
          page_size: 10,
          total_pages: 0,
          has_next: false,
        });
      }

      throw new Error(`Unexpected request: ${config.method} ${config.url}`);
    };

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/analyze/text"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    const textarea = await screen.findByLabelText("Claim or article text");
    const validText =
      "Officials in Geneva confirmed scheduled water pipeline maintenance across three central residential neighborhoods early today.";
    fireEvent.change(textarea, { target: { value: validText } });

    // 1st attempt: client timeout -> shows timeout error and retry button
    fireEvent.click(screen.getByRole("button", { name: /Analyze text/i }));
    await waitFor(() => {
      expect(screen.getByText("Analysis timed out")).toBeInTheDocument();
    });

    // 2nd attempt via Retry -> server 422 validation error with field issues (non-retryable)
    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));
    await waitFor(() => {
      expect(screen.getByText("Validation error")).toBeInTheDocument();
      expect(screen.getByText(/body\.text:/)).toBeInTheDocument();
      expect(screen.getByText(/req-text-422/)).toBeInTheDocument();
    });

    // 3rd attempt -> partial AnalysisResponse rendered with Partial badge
    fireEvent.click(screen.getByRole("button", { name: /Analyze text/i }));
    await waitFor(() => {
      expect(
        screen.getByText("Some analysis checks were unavailable."),
      ).toBeVisible();
      expect(
        screen.getByRole("link", { name: /Open full results report/i }),
      ).toBeInTheDocument();
    });

    // Navigate to full report page
    fireEvent.click(
      screen.getByRole("link", { name: /Open full results report/i }),
    );
    await waitFor(() => {
      expect(screen.getByText("Partial analysis result")).toBeInTheDocument();
      expect(
        screen.getByText(/Geneva \(GPE · User text\)/i),
      ).toBeInTheDocument();
    });
  });

  it("handles image upload workflow with partial module failure and network recovery", async () => {
    let imageAttempts = 0;
    const imageId = "33333333-4444-4555-8666-777777777777";

    httpClient.defaults.adapter = async (config) => {
      const health = defaultHealthHandler(config);
      if (health) {
        return health;
      }

      if (config.url === "/analyze/image" && config.method === "post") {
        imageAttempts += 1;
        if (imageAttempts === 1) {
          throw new AxiosError("Network Error", "ERR_NETWORK", config);
        }

        const form = config.data as FormData;
        expect(form.get("input_type")).toBe("screenshot");
        expect(form.get("text")).toBe("Posted online");

        config.onUploadProgress?.({
          loaded: 100,
          total: 100,
          bytes: 100,
          lengthComputable: true,
        });

        const base = makeResponse(imageId, {
          input_type: "screenshot",
          status: "partial",
        });
        base.results.vision = {
          schema_version: SCHEMA_VERSION,
          status: "failure",
          status_reason: "Vision module failed: RuntimeError",
          confidence: null,
          confidence_level: null,
          model_meta: null,
          sub_models: [],
          warnings: [],
          error: {
            code: "INFERENCE_FAILURE",
            message: "Simulated CV runtime crash",
            retryable: true,
            details: null,
          },
          processing_ms: 12,
          sampled_frame_count: 1,
          visual_risk_score: null,
          ela: null,
          exif: null,
          manipulation: null,
          deepfake: null,
        };
        return makeOk(config, base);
      }

      if (config.url === "/analyses") {
        return makeOk<AnalysisHistory>(config, {
          schema_version: SCHEMA_VERSION,
          items: [],
          total: 0,
          page: 1,
          page_size: 10,
          total_pages: 0,
          has_next: false,
        });
      }

      throw new Error(`Unexpected request: ${config.method} ${config.url}`);
    };

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/analyze/image"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    const fileInput = await screen.findByLabelText("Upload image file");
    const pngFile = new File(["png"], "tweet.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [pngFile] } });
    fireEvent.click(screen.getByText("Options"));
    fireEvent.change(screen.getByLabelText("Content type"), {
      target: { value: "screenshot" },
    });
    fireEvent.change(screen.getByLabelText("Accompanying text (optional)"), {
      target: { value: "Posted online" },
    });

    // 1st attempt: network unreachable
    fireEvent.click(screen.getByRole("button", { name: /Analyze image/i }));
    await waitFor(() => {
      expect(screen.getByText("Cannot reach backend")).toBeInTheDocument();
    });

    // Retry succeeds with partial response
    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));
    await waitFor(() => {
      expect(
        screen.getByText("Some analysis checks were unavailable."),
      ).toBeVisible();
      expect(
        screen.getByRole("link", { name: /Open full results report/i }),
      ).toBeInTheDocument();
    });

    // Open full report and verify module failure details are surfaced
    fireEvent.click(
      screen.getByRole("link", { name: /Open full results report/i }),
    );
    await waitFor(() => {
      expect(screen.getByText("Vision module error")).toBeInTheDocument();
      expect(
        screen.getByText("Simulated CV runtime crash"),
      ).toBeInTheDocument();
    });
  });

  it("handles video upload workflow, validation errors, report retrieval, and deletion", async () => {
    const videoId = "44444444-5555-4666-8777-888888888888";
    const records = new Map<string, AnalysisResponse>();
    let videoAttempts = 0;

    httpClient.defaults.adapter = async (config) => {
      const health = defaultHealthHandler(config);
      if (health) {
        return health;
      }

      if (config.url === "/analyze/video" && config.method === "post") {
        videoAttempts += 1;
        if (videoAttempts === 1) {
          throw makeHttpError(config, 422, {
            schema_version: SCHEMA_VERSION,
            error: {
              code: "VIDEO_DURATION_EXCEEDED",
              message: "Video duration 325.2s exceeds maximum of 300 seconds.",
              retryable: false,
              details: null,
            },
            issues: [],
            request_id: "req-vid-422",
            analysis_id: null,
            timestamp: "2026-11-28T12:00:00Z",
          });
        }

        const resp = makeResponse(videoId, {
          input_type: "video",
          status: "completed",
        });
        resp.final_result = {
          ...resp.final_result!,
          status: "success",
          confidence: 0.85,
          confidence_level: "high",
          overall_risk_score: 0.28,
          risk_tier: "low",
          assessment_label: "higher_credibility_indicators",
          evaluated_modalities: ["nlp"],
          unavailable_modalities: [],
        };
        records.set(videoId, resp);
        return makeOk(config, resp);
      }

      if (config.url === `/analyses/${videoId}` && config.method === "get") {
        const found = records.get(videoId);
        if (!found) {
          throw makeHttpError(config, 404, {
            schema_version: SCHEMA_VERSION,
            error: {
              code: "ANALYSIS_NOT_FOUND",
              message: `Analysis '${videoId}' was not found.`,
              retryable: false,
              details: null,
            },
            issues: [],
            request_id: "req-404",
            analysis_id: videoId,
            timestamp: "2026-11-28T12:00:00Z",
          });
        }
        return makeOk(config, found);
      }

      if (config.url === `/analyses/${videoId}` && config.method === "delete") {
        records.delete(videoId);
        return makeOk(config, undefined, 204);
      }

      if (config.url === "/analyses" && config.method === "get") {
        const items = Array.from(records.values()).map((r) => ({
          analysis_id: r.analysis_id,
          input_type: r.input_type,
          status: r.status,
          risk_tier: r.final_result?.risk_tier ?? null,
          overall_risk_score: r.final_result?.overall_risk_score ?? null,
          confidence: r.final_result?.confidence ?? null,
          title_or_snippet: "Uploaded video clip",
          location_count: 1,
          created_at: r.created_at,
          completed_at: r.completed_at,
        }));
        return makeOk<AnalysisHistory>(config, {
          schema_version: SCHEMA_VERSION,
          items,
          total: items.length,
          page: 1,
          page_size: 12,
          total_pages: items.length > 0 ? 1 : 0,
          has_next: false,
        });
      }

      throw new Error(`Unexpected request: ${config.method} ${config.url}`);
    };

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/analyze/video"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    const fileInput = await screen.findByLabelText("Upload video file");
    const mp4File = new File(["mp4-bytes"], "news-clip.mp4", {
      type: "video/mp4",
    });
    fireEvent.change(fileInput, { target: { files: [mp4File] } });

    // 1st attempt: backend rejects duration
    fireEvent.click(screen.getByRole("button", { name: /Analyze video/i }));
    await waitFor(() => {
      expect(screen.getByText("Validation error")).toBeInTheDocument();
      expect(screen.getByText(/VIDEO_DURATION_EXCEEDED/i)).toBeInTheDocument();
    });

    // 2nd attempt succeeds and renders inline report + link to /results/:id
    fireEvent.click(screen.getByRole("button", { name: /Analyze video/i }));
    await waitFor(() => {
      expect(screen.getByText("Higher credibility")).toBeInTheDocument();
      expect(
        screen.getByRole("link", { name: /Open full results report/i }),
      ).toBeInTheDocument();
    });

    // Navigate to full report page, refresh from backend, then delete report
    fireEvent.click(
      screen.getByRole("link", { name: /Open full results report/i }),
    );
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: `Delete report ${videoId}` }),
      ).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Refresh$/i }));
    await waitFor(() => {
      expect(screen.getByText("Higher credibility")).toBeInTheDocument();
    });

    fireEvent.click(
      screen.getByRole("button", { name: `Delete report ${videoId}` }),
    );
    expect(screen.getByRole("alertdialog")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Confirm delete/i }));
    await waitFor(() => {
      expect(screen.getByText("No analyses yet")).toBeInTheDocument();
    });
    expect(records.has(videoId)).toBe(false);
  });

  it("retrieves an uncached report directly by URL and shows 404 when missing", async () => {
    const missingId = "55555555-6666-4777-8888-999999999999";

    httpClient.defaults.adapter = async (config) => {
      const health = defaultHealthHandler(config);
      if (health) {
        return health;
      }
      if (config.url === `/analyses/${missingId}`) {
        throw makeHttpError(config, 404, {
          schema_version: SCHEMA_VERSION,
          error: {
            code: "ANALYSIS_NOT_FOUND",
            message: `Analysis '${missingId}' was not found.`,
            retryable: false,
            details: null,
          },
          issues: [],
          request_id: "req-missing-404",
          analysis_id: missingId,
          timestamp: "2026-11-28T12:00:00Z",
        });
      }
      if (config.url === "/analyses") {
        return makeOk<AnalysisHistory>(config, {
          schema_version: SCHEMA_VERSION,
          items: [],
          total: 0,
          page: 1,
          page_size: 10,
          total_pages: 0,
          has_next: false,
        });
      }
      throw new Error(`Unexpected request: ${config.method} ${config.url}`);
    };

    render(
      <AppProviders>
        <MemoryRouter initialEntries={[`/results/${missingId}`]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Couldn't load analysis results"),
      ).toBeInTheDocument();
      expect(screen.getByText(/ANALYSIS_NOT_FOUND/)).toBeInTheDocument();
      expect(screen.getByText(/req-missing-404/)).toBeInTheDocument();
    });
  });
});
