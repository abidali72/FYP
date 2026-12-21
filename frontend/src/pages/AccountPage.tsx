import { useEffect, useState, type FormEvent } from "react";
import {
  ArrowRight,
  Check,
  ArrowUpRight,
  ChevronDown,
  ShieldCheck,
  Eye,
  EyeOff,
  Layers,
  LockKeyhole,
  Mail,
  Plus,
} from "lucide-react";
import { Link } from "react-router-dom";
import accountKey from "../assets/account-key.webp";
import { ErrorAlert, LoadingState } from "../components/ui";
import { useAnalysisSession } from "../hooks/analysisSessionContext";
import {
  addWorkspace,
  loadAccount,
  signIn,
  signOut,
  type AccountSession,
} from "../services/accountService";
import {
  getSelectedWorkspace,
  selectWorkspace,
} from "../services/workspaceSelection";
import { normalizeApiError, type NormalizedApiError } from "../utils/errors";

import { AccountProfile } from "./AccountProfile";
import { WorkspaceMembers } from "./WorkspaceMembers";
import "./AccountPage.css";

const roleGuide = {
  owner: "You can manage members, assign admins and run analyses.",
  admin: "You can manage analysts and viewers and run analyses.",
  analyst: "You can run analyses and review saved reports.",
  viewer: "You have read-only access to this workspace.",
};

export function AccountPage() {
  const { clearAnalysisSession } = useAnalysisSession();
  const [account, setAccount] = useState<AccountSession | null>(null);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const [pending, setPending] = useState(false);
  const [register, setRegister] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);
  const [selection, setSelection] = useState(getSelectedWorkspace);
  const [passwordLength, setPasswordLength] = useState(0);
  const [caps, setCaps] = useState(false);
  const [createOpen, setCreateOpen] = useState(false);
  const [notice, setNotice] = useState("");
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

  function setActive(id: string | null) {
    setError(null);
    selectWorkspace(id);
    setSelection(id);
    setNotice("");
    setCreateOpen(false);
    clearAnalysisSession?.();
  }

  async function request(action: () => Promise<void>) {
    setError(null);
    if (pending) return;
    setNotice("");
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
      setPasswordLength(0);
      setCaps(false);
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
      const workspace = await addWorkspace(name.trim());
      setAccount(
        (state) =>
          state && { ...state, workspaces: [...state.workspaces, workspace] },
      );
      setActive(workspace.id);
      setNotice(workspace.name + " is now active.");
      form.reset();
    });
  }

  const actionLabel = register ? "Create account" : "Sign in";
  if (!account?.account_id) {
    return (
      <div className="ac ac-access">
        <div className="ac-entry ac-card">
          <header className="ac-welcome">
            <p className="aw-kicker">Workspace access</p>
            <h1>
              Your <em>account.</em>
            </h1>
            <p>
              {register
                ? "Create your first workspace to save reports and manage who can access them."
                : "Sign in to see your saved reports and switch between workspaces."}
            </p>
            <img src={accountKey} width="900" height="500" alt="" />
            {account && !account.require_auth && (
              <Link to="/workspace" className="ac-text">
                Continue as guest <ArrowUpRight size={16} />
              </Link>
            )}
          </header>
          <div className="ac-entry-form">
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
            {account && (
              <section className="ac-auth" aria-labelledby="access-title">
                <div className="ac-lock">
                  <LockKeyhole size={21} />
                </div>
                <h2 id="access-title">{actionLabel}</h2>
                <form onSubmit={handleCredentials} aria-busy={pending}>
                  <div>
                    <label htmlFor="access-email">Email address</label>
                    <div className="ac-field">
                      <Mail size={18} aria-hidden="true" />
                      <input
                        id="access-email"
                        name="email"
                        disabled={pending}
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
                        key={actionLabel}
                        id="access-password"
                        onChange={(e) =>
                          setPasswordLength(e.target.value.length)
                        }
                        onKeyUp={(e) => setCaps(e.getModifierState("CapsLock"))}
                        onBlur={() => setCaps(false)}
                        name="password"
                        disabled={pending}
                        type={showPassword ? "text" : "password"}
                        minLength={12}
                        maxLength={256}
                        placeholder={
                          register ? "Create a password" : "Enter your password"
                        }
                        autoComplete={
                          register ? "new-password" : "current-password"
                        }
                        aria-describedby={
                          register ? "password-hint" : undefined
                        }
                        required
                      />
                      <button
                        type="button"
                        aria-label={
                          showPassword ? "Hide password" : "Show password"
                        }
                        onClick={() => setShowPassword(!showPassword)}
                      >
                        {showPassword ? (
                          <EyeOff size={18} />
                        ) : (
                          <Eye size={18} />
                        )}
                      </button>
                    </div>
                    {caps && (
                      <p className="ac-note" role="status">
                        Caps Lock is on.
                      </p>
                    )}
                    {register && (
                      <p
                        id="password-hint"
                        className={
                          passwordLength >= 12 ? "ac-success" : "ac-note"
                        }
                      >
                        {passwordLength >= 12 ? (
                          <>
                            <Check size={15} />
                            Minimum length reached
                          </>
                        ) : (
                          "Use at least 12 characters."
                        )}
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
                          disabled={pending}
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
                        register
                          ? "Couldn’t create account"
                          : "Couldn’t sign in"
                      }
                      error={error}
                    />
                  )}
                  <button
                    type="submit"
                    className="ac-primary"
                    disabled={pending}
                  >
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
                    {register
                      ? "Already have an account?"
                      : "New to sentilliQ?"}
                    <button
                      type="button"
                      disabled={pending}
                      onClick={() => {
                        setRegister(!register);
                        setPasswordLength(0);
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
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="ac">
      <header className="ac-heading">
        <div>
          <p className="aw-kicker">Account</p>
          <h1>
            Profile &amp; <em>access.</em>
          </h1>
        </div>
        {chosen && (
          <Link to="/workspace" className="ac-primary">
            Open workspace <ArrowUpRight size={17} />
          </Link>
        )}
      </header>
      {error && <ErrorAlert error={error} className="mb-4" />}
      <div className="ac-settings">
        <AccountProfile
          key={account.account_id}
          email={account.email}
          id={account.account_id}
          pending={pending}
          onSignOut={() =>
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
        />
        <div className="ac-panels">
          <section
            className="ac-card ac-workspaces"
            aria-labelledby="ac-workspaces-title"
          >
            <header className="ac-card-heading">
              <Layers size={21} />
              <h2 id="ac-workspaces-title">Workspaces</h2>
              <span className="ac-count">{account.workspaces.length}</span>
              {chosen && (
                <button
                  type="button"
                  className="ac-text"
                  disabled={pending}
                  onClick={() => {
                    setError(null);
                    setCreateOpen(!createOpen);
                  }}
                  aria-expanded={createOpen}
                  aria-controls="ac-add"
                >
                  {createOpen ? (
                    "Cancel"
                  ) : (
                    <>
                      <Plus size={16} />
                      New workspace
                    </>
                  )}
                </button>
              )}
            </header>
            {chosen ? (
              <>
                <label htmlFor="ac-selected">Active workspace</label>
                <div className="ac-select">
                  <select
                    id="ac-selected"
                    value={chosen.id}
                    disabled={pending}
                    onChange={(event) => setActive(event.target.value)}
                  >
                    {account.workspaces.map((w) => (
                      <option key={w.id} value={w.id}>
                        {w.name} ({w.role})
                      </option>
                    ))}
                  </select>
                  <ChevronDown size={18} />
                </div>
                <div className="ac-permission">
                  <ShieldCheck size={18} />
                  <p>{roleGuide[chosen.role]}</p>
                </div>
              </>
            ) : (
              <p className="ac-note">
                Create your first workspace to get started.
              </p>
            )}
            <div id="ac-add" hidden={!!chosen && !createOpen}>
              {(!chosen || createOpen) && (
                <form className="ac-new" onSubmit={handleWorkspace}>
                  <label>
                    New workspace name
                    <input
                      name="name"
                      autoFocus={createOpen}
                      disabled={pending}
                      minLength={2}
                      maxLength={120}
                      required
                      placeholder="Workspace name"
                    />
                  </label>
                  <button
                    type="submit"
                    className="ac-primary"
                    disabled={pending}
                  >
                    <Plus size={16} />
                    Create workspace
                  </button>
                </form>
              )}
            </div>
            {notice && (
              <p className="ac-success" role="status">
                {notice}
              </p>
            )}
          </section>
          {chosen && canManage && (
            <WorkspaceMembers
              key={chosen.id}
              workspace={chosen}
              pending={pending}
              setPending={setPending}
            />
          )}
        </div>
      </div>
    </div>
  );
}
