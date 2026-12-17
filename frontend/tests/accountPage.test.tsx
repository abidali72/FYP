import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AccountPage } from "../src/pages/AccountPage";
import * as account from "../src/services/accountService";
import {
  getSelectedWorkspace,
  selectWorkspace,
} from "../src/services/workspaceSelection";

const visitor: account.AccountSession = {
  account_id: null,
  email: null,
  workspaces: [],
  registration_enabled: true,
  require_auth: false,
};
const member: account.AccountSession = {
  ...visitor,
  account_id: "abc",
  email: "journalist@example.org",
  workspaces: [
    { id: "desk", name: "City desk", role: "owner" },
    { id: "team", name: "Reports", role: "admin" },
    { id: "read", name: "Archive", role: "viewer" },
  ],
};

function openAccount(state: account.AccountSession) {
  vi.spyOn(account, "loadAccount").mockResolvedValue(state);
  render(
    <MemoryRouter>
      <AccountPage />
    </MemoryRouter>,
  );
}

describe("AccountPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    selectWorkspace(null);
  });

  it("respects disabled registration and lets users show and hide their password", async () => {
    openAccount({ ...visitor, registration_enabled: false });
    const password = await screen.findByLabelText("Password");
    expect(screen.queryByText("Create account")).not.toBeInTheDocument();
    expect(password).toHaveAttribute("autocomplete", "current-password");
    fireEvent.click(screen.getByRole("button", { name: "Show password" }));
    expect(password).toHaveAttribute("type", "text");
    fireEvent.click(screen.getByRole("button", { name: "Hide password" }));
    expect(password).toHaveAttribute("type", "password");
  });

  it("registers a workspace and returns to sign-in after sign-out", async () => {
    const signIn = vi.spyOn(account, "signIn").mockResolvedValue(member);
    vi.spyOn(account, "loadMembers").mockResolvedValue([]);
    vi.spyOn(account, "signOut").mockResolvedValue(undefined);
    openAccount(visitor);
    fireEvent.click(
      await screen.findByRole("button", { name: "Create account" }),
    );
    expect(screen.getByLabelText("Password")).toHaveAttribute(
      "autocomplete",
      "new-password",
    );
    fireEvent.change(screen.getByLabelText("Email address"), {
      target: { value: member.email },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "example-secret" },
    });
    fireEvent.change(screen.getByLabelText("Workspace name"), {
      target: { value: "City desk" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    const logout = await screen.findByRole("button", { name: "Sign out" });
    expect(signIn).toHaveBeenCalledWith(
      member.email,
      "example-secret",
      "City desk",
    );
    expect(getSelectedWorkspace()).toBe("desk");
    fireEvent.click(logout);
    expect(
      await screen.findByRole("heading", { name: "Sign in" }),
    ).toBeInTheDocument();
    expect(getSelectedWorkspace()).toBeNull();
  });

  it("resets member inputs on switch and restricts admin and viewer actions", async () => {
    const members = vi
      .spyOn(account, "loadMembers")
      .mockResolvedValue([
        { account_id: "xyz", email: "lead@example.org", role: "admin" },
      ]);
    openAccount(member);
    await screen.findByRole("button", { name: /Remove access/ });
    expect(screen.getByRole("option", { name: "Admin" })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Member account ID"), {
      target: { value: "abc" },
    });
    const active = screen.getByLabelText("Active workspace");
    fireEvent.change(active, { target: { value: "team" } });
    await screen.findByText("lead@example.org");
    expect(screen.getByLabelText("Member account ID")).toHaveValue("");
    expect(
      screen.queryByRole("option", { name: "Admin" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Remove access/ }),
    ).not.toBeInTheDocument();
    fireEvent.change(active, { target: { value: "read" } });
    expect(screen.queryByText("Workspace members")).not.toBeInTheDocument();
    expect(members).toHaveBeenCalledTimes(2);
  });

  it("can retry a failed session check", async () => {
    vi.spyOn(account, "loadAccount")
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValue(visitor);
    render(
      <MemoryRouter>
        <AccountPage />
      </MemoryRouter>,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
    await waitFor(() =>
      expect(screen.getByLabelText("Email address")).toBeInTheDocument(),
    );
  });
});
