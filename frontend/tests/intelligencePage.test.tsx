import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { IntelligencePage } from "../src/pages/IntelligencePage";
import * as accountService from "../src/services/accountService";
import { httpClient } from "../src/services/http";

describe("IntelligencePage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("lets visitors explore fictional events without calling workspace APIs", async () => {
    vi.spyOn(accountService, "loadAccount").mockResolvedValue({
      account_id: null,
      email: null,
      require_auth: false,
      registration_enabled: true,
      workspaces: [],
    });
    const get = vi.spyOn(httpClient, "get");
    render(
      <MemoryRouter initialEntries={["/intelligence"]}>
        <IntelligencePage />
      </MemoryRouter>,
    );
    expect(await screen.findByText("Sample data")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("searchbox"), {
      target: { value: "electric" },
    });
    expect(
      screen.queryByRole("button", { name: /Solar power/ }),
    ).not.toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: /City adds electric buses/ }),
    );
    expect(
      screen.getByText("New buses begin morning service"),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Timeline/ }));
    expect(
      screen.getByRole("list", { name: "Evidence timeline" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Alerts/ }));
    fireEvent.click(
      screen.getByRole("button", { name: /School energy projects/ }),
    );
    expect(
      screen.getByRole("heading", { name: /Solar power/ }),
    ).toBeInTheDocument();
    expect(
      screen.queryByLabelText("Investigation status"),
    ).not.toBeInTheDocument();
    expect(get).not.toHaveBeenCalled();
  });

  it("opens a linked workspace event in read-only mode for viewers", async () => {
    vi.spyOn(accountService, "loadAccount").mockResolvedValue({
      account_id: "reviewer",
      email: "reader@example.org",
      require_auth: true,
      registration_enabled: true,
      workspaces: [{ id: "team", name: "Newsroom", role: "viewer" }],
    });
    const event = {
      id: "linked",
      title: "Linked news report",
      state: "open",
      updated_at: "2026-06-12T06:00:00Z",
    };
    const get = vi.spyOn(httpClient, "get").mockImplementation(
      async (url) =>
        ({
          data: url.endsWith("/events/linked")
            ? {
                event,
                reports: [],
                timeline: [],
                report_count: 0,
                revision_count: 0,
              }
            : url.endsWith("/events")
              ? [event]
              : [],
        }) as never,
    );
    render(
      <MemoryRouter initialEntries={["/intelligence?event=linked"]}>
        <IntelligencePage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole("heading", { name: event.title }),
    ).toBeInTheDocument();
    expect(get).toHaveBeenCalledWith(
      "/workspaces/team/intelligence/events/linked",
      expect.anything(),
    );
    expect(screen.queryByText("Sample data")).not.toBeInTheDocument();
    expect(
      screen.queryByLabelText("Investigation status"),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Sources/ }));
    expect(
      screen.queryByRole("button", { name: "Add feed" }),
    ).not.toBeInTheDocument();
  });

  it("lets workspace managers add all curated Pakistani news channels in one click", async () => {
    const workspaceId = "11111111-2222-4333-8444-555555555555";
    let sources: {
      id: string;
      name: string;
      enabled: boolean;
      last_success_at: string | null;
      last_error: string | null;
    }[] = [];

    vi.spyOn(accountService, "loadAccount").mockResolvedValue({
      account_id: "aaaaaaaa-1111-4222-8333-444444444444",
      email: "desk@example.org",
      require_auth: true,
      registration_enabled: true,
      workspaces: [{ id: workspaceId, name: "Newsroom", role: "owner" }],
    });

    const getSpy = vi
      .spyOn(httpClient, "get")
      .mockImplementation(async (url) => {
        if (url.endsWith("/sources")) {
          return { data: sources } as never;
        }
        return { data: [] } as never;
      });

    const postSpy = vi
      .spyOn(httpClient, "post")
      .mockImplementation(async (url) => {
        if (url.endsWith("/sources/pakistan")) {
          sources = [
            {
              id: "src-1",
              name: "Dawn",
              enabled: true,
              last_success_at: null,
              last_error: null,
            },
            {
              id: "src-2",
              name: "Geo News",
              enabled: true,
              last_success_at: null,
              last_error: null,
            },
          ];
          return {
            data: { added_count: 19, total_curated: 19, sources: [] },
          } as never;
        }
        return { data: {} } as never;
      });

    render(
      <MemoryRouter initialEntries={["/intelligence"]}>
        <IntelligencePage />
      </MemoryRouter>,
    );

    const addButton = await screen.findByRole("button", {
      name: "Add Pakistani news channels",
    });
    fireEvent.click(addButton);

    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith(
        `/workspaces/${workspaceId}/intelligence/sources/pakistan`,
      );
    });

    expect(
      await screen.findByText("Added 19 of 19 Pakistani news channel feeds."),
    ).toBeInTheDocument();
    expect(await screen.findByText("Dawn")).toBeInTheDocument();
    expect(screen.getByText("Geo News")).toBeInTheDocument();

    const pollButton = screen.getByRole("button", { name: "Poll feeds now" });
    fireEvent.click(pollButton);
    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith(
        `/workspaces/${workspaceId}/intelligence/poll`,
      );
    });
    expect(getSpy).toHaveBeenCalled();
  });
});
