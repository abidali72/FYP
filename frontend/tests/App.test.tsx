import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { AppRoutes } from "../src/App";
import { AppProviders } from "../src/app/providers";
import * as analysisService from "../src/services/analysisService";
import * as healthService from "../src/services/healthService";
import { SCHEMA_VERSION } from "../src/types";

describe("Application shell, navigation, and routing", () => {
  beforeEach(() => {
    vi.spyOn(healthService, "fetchHealthStatus").mockResolvedValue({
      status: "ok",
      service: "multimodal-misinfo-api",
      version: "0.1.0",
      environment: "development",
    });
    vi.spyOn(healthService, "fetchReadinessStatus").mockResolvedValue({
      status: "ready",
      checks: {
        database: "connected",
        database_latency_ms: 4.2,
        model_registry: "loaded",
      },
      models_registered: 0,
      timestamp: "2026-11-28T12:00:00Z",
    });
    vi.spyOn(analysisService, "listAnalyses").mockImplementation(
      async (query) => {
        if (query?.input_type === "text") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 4,
            page: 1,
            page_size: 1,
            total_pages: 4,
            has_next: true,
          };
        }
        if (query?.input_type === "image") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 2,
            page: 1,
            page_size: 1,
            total_pages: 2,
            has_next: true,
          };
        }
        if (query?.input_type === "video") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 1,
            page: 1,
            page_size: 1,
            total_pages: 1,
            has_next: false,
          };
        }
        if (
          query?.input_type === "meme" ||
          query?.input_type === "screenshot" ||
          query?.input_type === "url"
        ) {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 0,
            page: 1,
            page_size: 1,
            total_pages: 0,
            has_next: false,
          };
        }
        return {
          schema_version: SCHEMA_VERSION,
          items: [],
          total: 7,
          page: 1,
          page_size: 12,
          total_pages: 1,
          has_next: false,
        };
      },
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("opens the public landing page without fetching workspace data", async () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );
    expect(
      screen.getByRole("heading", { name: /See beyond the headline/i }),
    ).toBeInTheDocument();
    expect(analysisService.listAnalyses).not.toHaveBeenCalled();
    const tools = screen.getByRole("button", { name: "Tools" });
    fireEvent.click(tools);
    expect(tools).toHaveAttribute("aria-expanded", "true");
    for (const mode of ["text", "url", "image", "video"]) {
      expect(
        document.querySelector(
          '#tool-links a[href="/analyze?mode=' + mode + '"]',
        ),
      ).toBeTruthy();
    }
    fireEvent.keyDown(document, { key: "Escape" });
    expect(tools).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(screen.getByRole("link", { name: /Open workspace/i }));
    expect(await screen.findByText("Total analyses")).toBeInTheDocument();
  });

  it("starts a new page at the top and keeps the scroll position when changing analysis tabs", async () => {
    const scroll = vi
      .spyOn(window, "scrollTo")
      .mockImplementation(() => undefined);
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/workspace"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );
    const nav = screen.getByRole("navigation", { name: "Primary navigation" });
    fireEvent.click(within(nav).getByRole("link", { name: "Analysis" }));
    const urlTab = await screen.findByRole("tab", { name: "URL" });
    expect(scroll).toHaveBeenCalledWith(0, 0);
    scroll.mockClear();
    fireEvent.click(urlTab);
    expect(urlTab).toHaveAttribute("aria-selected", "true");
    expect(scroll).not.toHaveBeenCalled();
  });

  it("renders all navigation links and real Overview Dashboard counts", async () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/workspace"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    expect(screen.getByText("sentilliQ")).toBeInTheDocument();

    const nav = screen.getByRole("navigation", { name: /Primary navigation/i });
    for (const name of [
      /^Overview$/i,
      /^Analysis$/i,
      /^Intelligence$/i,
      /^History$/i,
    ]) {
      expect(within(nav).getByRole("link", { name })).toBeInTheDocument();
    }
    const more = within(nav).getByRole("button", { name: /More/i });
    fireEvent.click(more);
    for (const name of [/^Results$/i, /^Geography$/i, /^About$/i]) {
      expect(within(nav).getByRole("link", { name })).toBeInTheDocument();
    }
    fireEvent.click(more);

    expect(
      screen.queryByRole("note", { name: "Disclaimer" }),
    ).not.toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
      expect(screen.getByText("7")).toBeInTheDocument();
      expect(screen.getByText("4")).toBeInTheDocument();
      expect(screen.getByText("2")).toBeInTheDocument();
      expect(screen.getByText("1")).toBeInTheDocument();
    });

    expect(screen.getByText("Total analyses")).toBeInTheDocument();
    expect(screen.getByText("Content types")).toBeInTheDocument();
    expect(screen.getByText("Model status")).toBeInTheDocument();
    expect(screen.getByText("Recent analyses")).toBeInTheDocument();
  });

  it("navigates across History, Geography, and About pages", async () => {
    await Promise.all([
      import("../src/pages/HistoryPage"),
      import("../src/pages/GeographicalDashboardPage"),
      import("../src/pages/AboutProjectPage"),
    ]);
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
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });

    const nav = screen.getByRole("navigation", { name: /Primary navigation/i });
    fireEvent.click(within(nav).getByRole("link", { name: /^History$/i }));
    await waitFor(() => {
      expect(screen.getByText(/No analyses yet/i)).toBeInTheDocument();
    });

    fireEvent.click(within(nav).getByRole("button", { name: /More/i }));
    fireEvent.click(within(nav).getByRole("link", { name: /^Geography$/i }));
    expect(
      await screen.findByRole("heading", { name: /Location map/i }),
    ).toBeInTheDocument();
    expect(
      await screen.findByText("No coordinates to display"),
    ).toBeInTheDocument();

    fireEvent.click(within(nav).getByRole("button", { name: /More/i }));
    fireEvent.click(within(nav).getByRole("link", { name: /^About$/i }));
    expect(
      await screen.findByRole("heading", {
        name: /About sentilliQ/i,
        level: 1,
      }),
    ).toBeInTheDocument();
  });

  it("explains module examples with keyboard tabs and links to each analysis mode", async () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/about"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );
    const first = await screen.findByRole("tab", {
      name: "NLP",
      selected: true,
    });
    expect(screen.getByRole("tabpanel")).toHaveTextContent("Lahore");
    fireEvent.keyDown(first, { key: "ArrowLeft" });
    const last = screen.getByRole("tab", { selected: true });
    expect(last).toHaveFocus();
    expect(screen.getByRole("tabpanel")).toHaveTextContent(
      "Combining the scores",
    );
    fireEvent.keyDown(last, { key: "Home" });
    expect(first).toHaveFocus();
    fireEvent.click(screen.getByRole("tab", { name: "OCR" }));
    expect(screen.getByRole("tabpanel")).toHaveTextContent("Text extraction");
    for (const mode of ["text", "url", "image", "video"]) {
      expect(
        screen.getByRole("link", { name: new RegExp("^" + mode + " ", "i") }),
      ).toHaveAttribute("href", "/analyze?mode=" + mode);
    }
  });

  it("closes the workspace navigation menu on Escape and restores focus", async () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/workspace"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });

    const openButton = screen.getByRole("button", {
      name: /Open navigation menu/i,
    });
    expect(openButton).toHaveAttribute("aria-expanded", "false");

    fireEvent.click(openButton);

    expect(screen.getByRole("link", { name: "Results" })).toBeInTheDocument();
    expect(openButton).toHaveAttribute("aria-expanded", "true");

    fireEvent.keyDown(document, { key: "Escape" });

    await waitFor(() => {
      expect(openButton).toHaveAttribute("aria-expanded", "false");
      expect(openButton).toHaveFocus();
      expect(
        screen.queryByRole("link", { name: "Results" }),
      ).not.toBeInTheDocument();
    });
  });

  it("renders NotFoundPage on unknown routes", async () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/unknown-route"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });

    expect(
      screen.getByRole("heading", { name: /Page not found/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Back to workspace/i }),
    ).toBeInTheDocument();
  });

  it("renders truthful empty database states when zero records exist", async () => {
    vi.spyOn(analysisService, "listAnalyses").mockResolvedValue({
      schema_version: SCHEMA_VERSION,
      items: [],
      total: 0,
      page: 1,
      page_size: 100,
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

    expect(screen.queryByText("Analysis activity")).not.toBeInTheDocument();
    expect(screen.queryByText("Risk levels")).not.toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Explore a sample report/i }),
    ).toHaveAttribute("href", "/results");
    expect(analysisService.listAnalyses).toHaveBeenCalledTimes(1);
    for (const mode of ["text", "url", "image", "video"]) {
      expect(
        screen.getByRole("link", {
          name: new RegExp("^" + mode + " analysis", "i"),
        }),
      ).toHaveAttribute("href", "/analyze?mode=" + mode);
    }
    expect(screen.getAllByText("Model unavailable").length).toBeGreaterThan(0);
  });

  it("renders real activity, content type, classification, model status, and recent analyses", async () => {
    const sampleItems = [
      {
        analysis_id: "aaaaaaaa-1111-4111-8111-111111111111",
        input_type: "text" as const,
        status: "completed" as const,
        risk_tier: "low" as const,
        overall_risk_score: 0.2,
        confidence: 0.88,
        title_or_snippet: "Verified municipal transit announcement",
        location_count: 1,
        created_at: "2026-11-28T09:00:00Z",
        completed_at: "2026-11-28T09:00:02Z",
      },
      {
        analysis_id: "bbbbbbbb-2222-4222-8222-222222222222",
        input_type: "meme" as const,
        status: "partial" as const,
        risk_tier: "high" as const,
        overall_risk_score: 0.78,
        confidence: 0.81,
        title_or_snippet: "Unconfirmed viral claim meme",
        location_count: 0,
        created_at: "2026-11-27T14:00:00Z",
        completed_at: "2026-11-27T14:00:03Z",
      },
      {
        analysis_id: "cccccccc-3333-4333-8333-333333333333",
        input_type: "video" as const,
        status: "partial" as const,
        risk_tier: "inconclusive" as const,
        overall_risk_score: null,
        confidence: null,
        title_or_snippet: "Clip with unloaded checkpoints",
        location_count: 0,
        created_at: "2026-11-27T10:00:00Z",
        completed_at: "2026-11-27T10:00:04Z",
      },
    ];

    vi.spyOn(analysisService, "listAnalyses").mockImplementation(
      async (query) => {
        if (query?.input_type === "text") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 1,
            page: 1,
            page_size: 1,
            total_pages: 1,
            has_next: false,
          };
        }
        if (query?.input_type === "meme") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 1,
            page: 1,
            page_size: 1,
            total_pages: 1,
            has_next: false,
          };
        }
        if (query?.input_type === "video") {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 1,
            page: 1,
            page_size: 1,
            total_pages: 1,
            has_next: false,
          };
        }
        if (query?.input_type) {
          return {
            schema_version: SCHEMA_VERSION,
            items: [],
            total: 0,
            page: 1,
            page_size: 1,
            total_pages: 0,
            has_next: false,
          };
        }
        return {
          schema_version: SCHEMA_VERSION,
          items: sampleItems,
          total: 3,
          page: 1,
          page_size: 100,
          total_pages: 1,
          has_next: false,
        };
      },
    );

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/workspace"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Verified municipal transit announcement"),
      ).toBeInTheDocument();
    });

    expect(screen.getByText("Analysis activity")).toBeInTheDocument();
    expect(
      screen.getByRole("list", { name: "7-day analysis activity" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: /Content type distribution/i }),
    ).toBeInTheDocument();
    expect(screen.getByText("3 total")).toBeInTheDocument();
    expect(
      screen.getByRole("list", { name: "Classification distribution" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Credibility 80.0%")).toBeInTheDocument();
    expect(screen.getByText("Credibility Unavailable")).toBeInTheDocument();
  });

  it("reports per-modality model readiness truthfully using registered_roles", async () => {
    vi.spyOn(healthService, "fetchReadinessStatus").mockResolvedValue({
      status: "ready",
      checks: {
        database: "connected",
        database_latency_ms: 3.1,
        model_registry: "loaded",
      },
      models_registered: 1,
      registered_roles: ["nlp_credibility"],
      timestamp: "2026-11-29T12:00:00Z",
    });

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/workspace"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    );

    await waitFor(() => {
      expect(screen.getByText("Text credibility")).toBeInTheDocument();
      expect(screen.getByText("Registered")).toBeInTheDocument();
    });
    expect(
      screen.getByText("Image checks (ELA, EXIF) only"),
    ).toBeInTheDocument();
  });
});
