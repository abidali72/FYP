import { useEffect, useState, type FormEvent } from "react";
import {
  ArrowRight,
  Check,
  Copy,
  Eye,
  EyeOff,
  Layers,
  LockKeyhole,
  LogOut,
  Mail,
  Plus,
  UsersRound,
} from "lucide-react";
import { Link } from "react-router-dom";
import accountKey from "../assets/account-key.webp";
import { ErrorAlert, LoadingState } from "../components/ui";
import { useAnalysisSession } from "../hooks/analysisSessionContext";
import {
  addWorkspace,
  grantMembership,
  loadAccount,
  loadMembers,
  revokeMembership,
  signIn,
  signOut,
  type AccountSession,
  type GrantedRole,
  type WorkspaceMember,
} from "../services/accountService";
import {
  getSelectedWorkspace,
  selectWorkspace,
} from "../services/workspaceSelection";
import { normalizeApiError, type NormalizedApiError } from "../utils/errors";

import "./AccountPage.css";

function AccountId({ id }: { id: string }) {
  const [status, setStatus] = useState("");
  async function copyId() {
    try {
      await navigator.clipboard.writeText(id);
      setStatus("Copied");
    } catch {
      setStatus("Select the ID to copy it manually.");
    }
  }
  return (
    <div>
      <label htmlFor="account-id">Account ID</label>
      <div className="ac-field">
        <output id="account-id">{id}</output>
        <button
          type="button"
          onClick={() => void copyId()}
          aria-label="Copy account ID"
          title="Copy account ID"
        >
          {status === "Copied" ? <Check size={18} /> : <Copy size={17} />}
        </button>
      </div>
      {status && (
        <p className="ac-note" role="status">
          {status}
        </p>
      )}
    </div>
  );
}

export function AccountPage() {
  const { clearAnalysisSession } = useAnalysisSession();
  const [account, setAccount] = useState<AccountSession | null>(null);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const [pending, setPending] = useState(false);
  const [register, setRegister] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);
  const [selection, setSelection] = useState(getSelectedWorkspace);
  const [members, setMembers] = useState<WorkspaceMember[]>([]);
  const [reload, setReload] = useState(0);
  const chosen =
    account?.workspaces.find((workspace) => workspace.id === selection) ??
    account?.workspaces[0];
  const canManage = chosen?.role === "owner" || chosen?.role === "admin";

  useEffect(() => {
    const controller = new AbortController();
    void loadAccount(controller.signal)
      .then((state) => {
        if (controller.signal.aborted) return;
        setAccount(state);
        const available = state.workspaces.find(
          (workspace) => workspace.id === getSelectedWorkspace(),
        );
        selectWorkspace(available?.id ?? state.workspaces[0]?.id ?? null);
        setSelection(getSelectedWorkspace());
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(normalizeApiError(cause));
      });
    return () => controller.abort();
  }, [sessionAttempt]);

  useEffect(() => {
    if (!chosen || !canManage) return;
    const controller = new AbortController();
    void loadMembers(chosen.id, controller.signal)
      .then((results) => {
        if (!controller.signal.aborted) setMembers(results);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(normalizeApiError(cause));
      });
    return () => controller.abort();
  }, [chosen, canManage, reload]);

  function setActive(id: string | null) {
    setError(null);
    selectWorkspace(id);
    setSelection(id);
    setMembers([]);
    clearAnalysisSession?.();
  }

  async function request(action: () => Promise<void>) {
    setError(null);
    setPending(true);
    try {
      await action();
    } catch (cause) {
      setError(normalizeApiError(cause));
    } finally {
      setPending(false);
    }
  }

  function handleCredentials(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const values = new FormData(form);
    void request(async () => {
      const state = await signIn(
        String(values.get("email")),
        String(values.get("password")),
        register ? String(values.get("workspace")) : undefined,
      );
      form.reset();
      setActive(state.workspaces[0]?.id ?? null);
      setShowPassword(false);
      setRegister(false);
      setAccount(state);
    });
  }

  function handleWorkspace(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const name = String(new FormData(form).get("name"));
    void request(async () => {
      const workspace = await addWorkspace(name);
      setAccount(
        (state) =>
          state && { ...state, workspaces: [...state.workspaces, workspace] },
      );
      setActive(workspace.id);
      form.reset();
    });
  }

  function handleMembership(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!chosen) return;
    const form = event.currentTarget;
    const values = new FormData(form);
    void request(async () => {
      await grantMembership(
        chosen.id,
        String(values.get("account")),
        values.get("role") as GrantedRole,
      );
      form.reset();
      setReload((count) => count + 1);
    });
  }

  const actionLabel = register ? "Create account" : "Sign in";
  return (
    <div className={account?.account_id ? "ac" : "ac ac-access"}>
      <header className="aw-intro">
        <div>
          <p className="aw-kicker">Workspace access</p>
          <h1>
            Your <em>account.</em>
          </h1>
          <p className="aw-lede">
            {account?.account_id
              ? "View your account details and manage workspace access."
              : "Access your saved analyses, switch workspaces and collaborate with your team."}
          </p>
          {account?.account_id && (
            <Link to="/workspace" className="ac-primary">
              Open workspace <ArrowRight size={17} />
            </Link>
          )}
        </div>
        <img src={accountKey} width="900" height="500" alt="" />
      </header>
      {!account &&
        (error ? (
          <ErrorAlert
            title="Couldn’t check your session"
            error={error}
            onRetry={() => {
              setError(null);
              setSessionAttempt((n) => n + 1);
            }}
          />
        ) : (
          <LoadingState title="Checking your session" />
        ))}
      {account && !account.account_id && (
        <section className="ac-card ac-auth" aria-labelledby="access-title">
          <h2 id="access-title">{actionLabel}</h2>
          <form onSubmit={handleCredentials} aria-busy={pending}>
            <div>
              <label htmlFor="access-email">Email address</label>
              <div className="ac-field">
                <Mail size={18} aria-hidden="true" />
                <input
                  id="access-email"
                  name="email"
                  type="email"
                  placeholder="you@example.com"
                  maxLength={254}
                  autoComplete="username"
                  required
                />
              </div>
            </div>
            <div>
              <label htmlFor="access-password">Password</label>
              <div className="ac-field">
                <LockKeyhole size={18} aria-hidden="true" />
                <input
                  id="access-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  minLength={12}
                  maxLength={256}
                  placeholder={
                    register ? "Create a password" : "Enter your password"
                  }
                  autoComplete={register ? "new-password" : "current-password"}
                  aria-describedby={register ? "password-hint" : undefined}
                  required
                />
                <button
                  type="button"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword(!showPassword)}
                >
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
              {register && (
                <p id="password-hint" className="ac-note">
                  Use at least 12 characters.
                </p>
              )}
            </div>
            {register && (
              <div>
                <label htmlFor="access-workspace">Workspace name</label>
                <div className="ac-field">
                  <Layers size={18} aria-hidden="true" />
                  <input
                    id="access-workspace"
                    name="workspace"
                    placeholder="My newsroom"
                    minLength={2}
                    maxLength={120}
                    required
                  />
                </div>
              </div>
            )}
            {error && (
              <ErrorAlert
                title={
                  register ? "Couldn’t create account" : "Couldn’t sign in"
                }
                error={error}
              />
            )}
            <button type="submit" className="ac-primary" disabled={pending}>
              {pending
                ? register
                  ? "Creating account…"
                  : "Signing in…"
                : actionLabel}
              <ArrowRight size={18} aria-hidden="true" />
            </button>
          </form>
          {account.registration_enabled && (
            <div className="ac-switch">
              {register ? "Already have an account?" : "New to sentilliQ?"}
              <button
                type="button"
                disabled={pending}
                onClick={() => {
                  setRegister(!register);
                  setShowPassword(false);
                  setError(null);
                }}
              >
                {register ? "Sign in" : "Create account"}
              </button>
            </div>
          )}
        </section>
      )}

      {account?.account_id && (
        <div className="ac-settings">
          {error && <ErrorAlert error={error} className="ac-wide" />}
          <section className="ac-card">
            <h2>Profile</h2>
            <div className="ac-profile">
              <span className="ac-avatar" aria-hidden="true">
                {account.email?.[0]}
              </span>
              <div>
                <p className="ac-note">Signed in as</p>
                {account.email}
              </div>
            </div>
            <AccountId id={account.account_id} />
            <button
              type="button"
              className="ac-secondary"
              disabled={pending}
              onClick={() =>
                void request(async () => {
                  await signOut();
                  setActive(null);
                  setAccount({
                    ...account,
                    account_id: null,
                    email: null,
                    workspaces: [],
                  });
                })
              }
            >
              <LogOut size={16} />
              Sign out
            </button>
          </section>
          <section className="ac-card">
            <h2>Workspaces</h2>
            {chosen ? (
              <label>
                Active workspace
                <select
                  value={chosen.id}
                  disabled={pending}
                  onChange={(event) => setActive(event.target.value)}
                >
                  {account.workspaces.map((workspace) => (
                    <option key={workspace.id} value={workspace.id}>
                      {workspace.name} ({workspace.role})
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <p>Create a workspace to get started.</p>
            )}
            <form onSubmit={handleWorkspace}>
              <label>
                New workspace name
                <input
                  name="name"
                  placeholder="Workspace name"
                  minLength={2}
                  maxLength={120}
                  required
                />
              </label>
              <button type="submit" className="ac-primary" disabled={pending}>
                <Plus size={17} />
                Create workspace
              </button>
            </form>
          </section>
          {chosen && canManage && (
            <section key={chosen.id} className="ac-card ac-wide ac-team">
              <h2>Workspace members</h2>
              <ul aria-label="Workspace members">
                {members.map((member) => (
                  <li key={member.account_id}>
                    <span className="ac-avatar" aria-hidden="true">
                      {member.email[0]}
                    </span>
                    <span className="ac-email">{member.email}</span>
                    <span className="ac-role">{member.role}</span>
                    {member.role !== "owner" &&
                      (chosen.role === "owner" || member.role !== "admin") && (
                        <button
                          className="ac-remove"
                          type="button"
                          disabled={pending}
                          aria-label={`Remove access for ${member.email}`}
                          onClick={() =>
                            void request(async () => {
                              await revokeMembership(
                                chosen.id,
                                member.account_id,
                              );
                              setReload((count) => count + 1);
                            })
                          }
                        >
                          Remove access
                        </button>
                      )}
                  </li>
                ))}
              </ul>
              <form onSubmit={handleMembership}>
                <label>
                  Member account ID
                  <input
                    name="account"
                    placeholder="Paste an account ID"
                    required
                  />
                </label>
                <label>
                  Member role
                  <select name="role" defaultValue="analyst">
                    <option value="analyst">Analyst</option>
                    <option value="viewer">Viewer</option>
                    {chosen.role === "owner" && (
                      <option value="admin">Admin</option>
                    )}
                  </select>
                </label>
                <button type="submit" className="ac-primary" disabled={pending}>
                  <UsersRound size={17} />
                  Save access
                </button>
              </form>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
