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
  return render(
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

  it("respects guest access settings and clears the password on a form switch", async () => {
    const view = openAccount({ ...visitor, require_auth: true });
    const password = await screen.findByLabelText("Password");
    expect(
      screen.queryByRole("link", { name: "Continue as guest" }),
    ).toBeNull();
    fireEvent.change(password, { target: { value: "sample passphrase" } });
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect(screen.getByLabelText("Password")).toHaveValue("");
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "sample passphrase" },
    });
    expect(screen.getByText(/Minimum length reached/)).toBeInTheDocument();
    view.unmount();
    openAccount(visitor);
    expect(
      await screen.findByRole("link", { name: "Continue as guest" }),
    ).toHaveAttribute("href", "/workspace");
  });

  it("saves profile preferences per account and resets them on request", async () => {
    const viewer = { ...member, workspaces: [member.workspaces[2]] };
    const first = openAccount(viewer);
    fireEvent.click(
      await screen.findByRole("button", { name: "Edit profile" }),
    );
    fireEvent.change(screen.getByLabelText("Display name"), {
      target: { value: "City Reporter" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Teal" }));
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
    expect(
      screen.getByText("Profile saved in this browser."),
    ).toBeInTheDocument();
    first.unmount();
    const other = openAccount({ ...viewer, account_id: "another" });
    expect(
      await screen.findByRole("heading", { name: "Profile" }),
    ).toBeInTheDocument();
    expect(screen.queryByText("City Reporter")).toBeNull();
    other.unmount();
    openAccount(viewer);
    expect(
      await screen.findByRole("heading", { name: "City Reporter" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Edit profile" }));
    expect(screen.getByRole("button", { name: "Teal" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Reset local profile" }),
    );
    expect(
      screen.getByRole("heading", { name: "Profile" }),
    ).toBeInTheDocument();
    expect(localStorage.getItem("sentilliq.profile.abc")).toBeNull();
  });

  it("retries a failed member list without losing workspace selection", async () => {
    vi.spyOn(account, "loadMembers")
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValue([]);
    openAccount(member);
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText("No members to display."),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Active workspace")).toHaveValue("desk");
  });

  it("creates and selects a workspace without losing the signed-in profile", async () => {
    const create = vi
      .spyOn(account, "addWorkspace")
      .mockResolvedValue({ id: "new", name: "Sports", role: "owner" });
    vi.spyOn(account, "loadMembers").mockResolvedValue([]);
    openAccount({ ...member, workspaces: [] });
    fireEvent.change(await screen.findByLabelText("New workspace name"), {
      target: { value: " Sports " },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create workspace" }));
    expect(await screen.findByLabelText("Active workspace")).toHaveValue("new");
    expect(create).toHaveBeenCalledWith("Sports");
    expect(getSelectedWorkspace()).toBe("new");
    expect(screen.getByText("journalist@example.org")).toBeInTheDocument();
  });

  it("edits a role and waits for confirmation before revoking workspace access", async () => {
    const colleague = {
      account_id: "other",
      email: "editor@example.org",
      role: "analyst" as const,
    };
    vi.spyOn(account, "loadMembers").mockResolvedValue([colleague]);
    const update = vi
      .spyOn(account, "grantMembership")
      .mockResolvedValue({ ...colleague, role: "viewer" });
    const remove = vi
      .spyOn(account, "revokeMembership")
      .mockResolvedValue(undefined);
    openAccount(member);
    fireEvent.click(
      await screen.findByRole("button", { name: /Change role for editor/ }),
    );
    expect(screen.getByLabelText("Member account ID")).toHaveValue("other");
    fireEvent.change(screen.getByLabelText("Member role"), {
      target: { value: "viewer" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save access" }));
    expect(await screen.findByText(/Saved viewer access/)).toBeInTheDocument();
    expect(update).toHaveBeenCalledWith("desk", "other", "viewer");
    const trash = screen.getByRole("button", {
      name: /Remove access for editor/,
    });
    fireEvent.click(trash);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(remove).not.toHaveBeenCalled();
    fireEvent.click(trash);
    fireEvent.click(screen.getByRole("button", { name: "Confirm removal" }));
    await waitFor(() => expect(screen.queryByText(colleague.email)).toBeNull());
    expect(remove).toHaveBeenCalledWith("desk", "other");
  });
});
