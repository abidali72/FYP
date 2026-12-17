import { useEffect, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Bell,
  Eye,
  Plus,
  Radio,
  RefreshCw,
  Rss,
  ScanEye,
  Users,
} from "lucide-react";
import dish from "../assets/intelligence-dish.webp";
import { ErrorAlert, LoadingState } from "../components/ui";
import { EventDesk } from "../features/intelligence/EventDesk";
import type {
  Alert,
  Feed,
  Incident,
  Investigation,
  Snapshot,
  Watch,
} from "../features/intelligence/intelligence";
import { sampleSnapshot, sampleStories } from "../features/intelligence/sample";
import "./IntelligencePage.css";
import { loadAccount, type Workspace } from "../services/accountService";
import { httpClient } from "../services/http";
import {
  getSelectedWorkspace,
  selectWorkspace,
} from "../services/workspaceSelection";
import {
  formatTimestamp,
  normalizeApiError,
  type NormalizedApiError,
} from "../utils";

const sections = [
  { id: "events", label: "Events", icon: Radio },
  { id: "sources", label: "Sources", icon: Rss },
  { id: "watches", label: "Watch rules", icon: ScanEye },
  { id: "alerts", label: "Alerts", icon: Bell },
] as const;
const input =
  "mt-1 block w-full rounded-md border border-border-subtle bg-canvas px-3 py-2 text-sm text-ink";
export function IntelligencePage() {
  const [workspace, setWorkspace] = useState<Workspace | null | undefined>();
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [detail, setDetail] = useState<Investigation | null>(null);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const [seedMessage, setSeedMessage] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [revision, refresh] = useState(0);
  const [query, setQuery] = useSearchParams();
  const [signedIn, setSignedIn] = useState(false);
  const [accountAttempt, retryAccount] = useState(0);
  const [updating, setUpdating] = useState(false);
  const [addingFeed, setAddingFeed] = useState(false);
  const [addingWatch, setAddingWatch] = useState(false);
  const section =
    sections.find((item) => item.id === query.get("view"))?.id ?? "events";
  const preview = workspace === null;
  const data = preview ? sampleSnapshot : snapshot;
  const eventId = preview
    ? (sampleStories.find((story) => story.event.id === query.get("sample"))
        ?.event.id ?? null)
    : query.get("event") || null;
  const activeId =
    section === "events" ? (eventId ?? data?.events[0]?.id ?? null) : null;
  const base = workspace ? `/workspaces/${workspace.id}/intelligence` : null;
  const manager = workspace?.role === "owner" || workspace?.role === "admin";

  useEffect(() => {
    const controller = new AbortController();
    void loadAccount(controller.signal)
      .then((account) => {
        if (controller.signal.aborted) return;
        const selected = account.workspaces.find(
          (item) => item.id === getSelectedWorkspace(),
        );
        const resolved = selected ?? account.workspaces[0] ?? null;
        if (!account.account_id) {
          selectWorkspace(null);
        } else if (getSelectedWorkspace() && !selected) {
          selectWorkspace(resolved?.id ?? null);
        }
        setSignedIn(!!account.account_id);
        setWorkspace(resolved);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(normalizeApiError(cause));
      });
    return () => controller.abort();
  }, [accountAttempt]);

  useEffect(() => {
    if (!base) return;
    const controller = new AbortController();
    setUpdating(true);
    const options = { signal: controller.signal };
    void Promise.all([
      httpClient.get<Feed[]>(`${base}/sources`, options),
      httpClient.get<Incident[]>(`${base}/events`, options),
      httpClient.get<Watch[]>(`${base}/watches`, options),
      httpClient.get<Alert[]>(`${base}/alerts`, options),
    ])
      .then(([sources, events, watches, alerts]) => {
        if (!controller.signal.aborted)
          setSnapshot({
            sources: sources.data,
            events: events.data,
            watches: watches.data,
            alerts: alerts.data,
          });
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(normalizeApiError(cause));
      })
      .finally(() => {
        if (!controller.signal.aborted) setUpdating(false);
      });
    return () => controller.abort();
  }, [base, revision]);

  useEffect(() => {
    if (!base || !activeId) return;
    const controller = new AbortController();
    void httpClient
      .get<Investigation>(`${base}/events/${encodeURIComponent(activeId)}`, {
        signal: controller.signal,
      })
      .then(({ data }) => {
        if (!controller.signal.aborted) setDetail(data);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(normalizeApiError(cause));
      });
    return () => controller.abort();
  }, [base, activeId, revision]);

  function mutate(action: () => Promise<unknown>) {
    setPending(true);
    setError(null);
    setSeedMessage(null);
    void action()
      .then(() => refresh((count) => count + 1))
      .catch((cause: unknown) => setError(normalizeApiError(cause)))
      .finally(() => setPending(false));
  }

  function addPakistaniChannels() {
    if (!base) return;
    setPending(true);
    setError(null);
    setSeedMessage(null);
    void httpClient
      .post<{ added_count: number; total_curated: number }>(
        `${base}/sources/pakistan`,
      )
      .then(({ data }) => {
        setSeedMessage(
          data.added_count > 0
            ? `Added ${data.added_count} of ${data.total_curated} Pakistani news channel feeds.`
            : `All ${data.total_curated} curated Pakistani news channel feeds are already registered.`,
        );
        setQuery({ view: "sources" });
        refresh((count) => count + 1);
      })
      .catch((cause: unknown) => setError(normalizeApiError(cause)))
      .finally(() => setPending(false));
  }

  function pollFeeds() {
    if (!base) return;
    setPending(true);
    setError(null);
    setSeedMessage(null);
    void httpClient
      .post<{
        polled_sources: number;
        succeeded_sources: number;
        failed_sources: number;
        reports_added: number;
        reports_updated: number;
      }>(`${base}/poll`)
      .then(({ data }) => {
        setSeedMessage(
          data.polled_sources > 0
            ? `Polled ${data.polled_sources} feed(s): ${data.reports_added} new report(s), ${data.reports_updated} updated.`
            : "No active feeds are ready to poll right now.",
        );
        refresh((count) => count + 1);
      })
      .catch((cause: unknown) => setError(normalizeApiError(cause)))
      .finally(() => setPending(false));
  }

  function registerFeed(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!base) return;
    const form = event.currentTarget;
    const values = new FormData(form);
    mutate(async () => {
      await httpClient.post(`${base}/sources`, {
        name: String(values.get("name")),
        url: String(values.get("url")),
        permission_note: String(values.get("permission")),
        interval_seconds: Number(values.get("interval")) * 60,
      });
      form.reset();
      setAddingFeed(false);
    });
  }

  function createWatch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!base) return;
    const form = event.currentTarget;
    const values = new FormData(form);
    mutate(async () => {
      await httpClient.post(`${base}/watches`, {
        name: String(values.get("name")),
        keywords: String(values.get("keywords")),
        priority: String(values.get("priority")),
      });
      form.reset();
      setAddingWatch(false);
    });
  }

  const selected = preview
    ? (sampleStories.find((story) => story.event.id === activeId) ?? null)
    : detail?.event.id === activeId
      ? detail
      : null;
  const openEvent = (id: string | null) => {
    if (error && (id ?? data?.events[0]?.id) === activeId)
      refresh((n) => n + 1);
    setError(null);
    setSeedMessage(null);
    setQuery(id ? { [preview ? "sample" : "event"]: id } : {});
  };
  const changeSection = (id: string) => {
    if (section === id && !eventId) return;
    if (id === "events") return openEvent(null);
    setError(null);
    setSeedMessage(null);
    setQuery({ view: id });
  };
  const addChannels = manager && (
    <button
      type="button"
      className="iq-btn"
      disabled={pending}
      onClick={addPakistaniChannels}
    >
      <Plus size={16} />
      Add Pakistani news channels
    </button>
  );
  return (
    <div className="iq">
      <div className="aw-intro iq-intro">
        <div>
          <p className="aw-kicker">News monitoring</p>
          <h1>
            Event <em>intelligence.</em>
          </h1>
          <p className="aw-lede">
            Follow stories across sources, track changes, and get alerts when
            reports match your keywords.
          </p>
          {preview && (
            <Link to="/account" className="iq-btn iq-primary">
              {signedIn ? "Manage workspaces" : "Sign in to workspace"}
              <ArrowRight size={18} />
            </Link>
          )}
          {workspace && (
            <div className="iq-workspace">
              <Link to="/account">
                <Users size={17} />
                {workspace.name}
              </Link>
              <button
                onClick={() => {
                  setError(null);
                  refresh((n) => n + 1);
                }}
                disabled={pending || updating}
              >
                <RefreshCw
                  size={15}
                  className={updating ? "animate-spin" : ""}
                />{" "}
                Refresh
              </button>
            </div>
          )}
        </div>
        <img src={dish} alt="" width="900" height="520" />
      </div>
      {error && (
        <ErrorAlert
          className="mb-5"
          error={error}
          onRetry={() => {
            setError(null);
            if (workspace === undefined) retryAccount((n) => n + 1);
            else refresh((n) => n + 1);
          }}
        />
      )}
      {!data && !error && (
        <LoadingState title="Loading workspace intelligence" />
      )}
      {data && (
        <section
          className="iq-panel"
          aria-label={preview ? "Workspace preview" : "Workspace intelligence"}
        >
          <div className="iq-switcher">
            <div role="group" aria-label="Intelligence sections">
              {sections.map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  aria-pressed={section === id}
                  onClick={() => changeSection(id)}
                >
                  <Icon size={18} />
                  {label} <span>{data[id].length}</span>
                </button>
              ))}
            </div>
            {preview && (
              <span
                className="iq-preview"
                title="Fictional reports for exploring the workspace"
              >
                <Eye size={15} />
                Sample data
              </span>
            )}
          </div>
          {seedMessage && (
            <p className="iq-message" role="status">
              {seedMessage}
            </p>
          )}
          {section === "events" &&
            (data.events.length || eventId ? (
              <EventDesk
                events={data.events}
                selectedId={eventId}
                detail={selected}
                pending={pending}
                failed={!!error}
                onSelect={openEvent}
                onChange={
                  workspace && workspace.role !== "viewer" && selected
                    ? (state) =>
                        mutate(() =>
                          httpClient.patch(
                            `${base}/events/${selected.event.id}`,
                            { state },
                          ),
                        )
                    : undefined
                }
              />
            ) : (
              <div className="iq-blank">
                <Radio size={30} />
                <h2>No events yet</h2>
                <p>
                  {data.sources.length
                    ? "New reports will appear here once your feeds collect them."
                    : manager
                      ? "Connect a news feed to start monitoring stories."
                      : "A workspace manager can add your first news feed."}
                </p>
                <div className="iq-buttons">
                  {!data.sources.length && addChannels}
                  {manager && data.sources.length > 0 && (
                    <button
                      type="button"
                      className="iq-btn"
                      disabled={pending}
                      onClick={pollFeeds}
                    >
                      <RefreshCw size={15} />
                      Poll feeds now
                    </button>
                  )}
                  <button
                    className="iq-btn iq-primary"
                    onClick={() => changeSection("sources")}
                  >
                    View sources
                    <ArrowRight size={16} />
                  </button>
                </div>
              </div>
            ))}
          {section === "sources" && (
            <section className="iq-section">
              <div className="iq-between">
                <h2>Information sources</h2>
                {manager && (
                  <div className="iq-buttons">
                    {data.sources.length > 0 && (
                      <button
                        type="button"
                        className="iq-btn"
                        disabled={pending}
                        onClick={pollFeeds}
                      >
                        <RefreshCw size={15} />
                        Poll feeds now
                      </button>
                    )}
                    {addChannels}
                    <button
                      className={addingFeed ? "iq-btn" : "iq-btn iq-primary"}
                      aria-expanded={addingFeed}
                      onClick={() => setAddingFeed(!addingFeed)}
                    >
                      {addingFeed ? "Cancel" : "Add feed"}
                    </button>
                  </div>
                )}
              </div>
              {manager && addingFeed && (
                <form onSubmit={registerFeed} className="iq-form">
                  <label className="block text-sm">
                    Feed name{" "}
                    <input
                      name="name"
                      className={input}
                      required
                      minLength={2}
                      maxLength={120}
                    />
                  </label>
                  <label className="block text-sm">
                    RSS or Atom URL{" "}
                    <input name="url" type="url" className={input} required />
                  </label>
                  <label className="block text-sm">
                    Permission and terms{" "}
                    <textarea
                      name="permission"
                      className={input}
                      required
                      minLength={10}
                      maxLength={500}
                    />
                  </label>
                  <label className="block text-sm">
                    Poll interval in minutes{" "}
                    <input
                      name="interval"
                      type="number"
                      className={input}
                      required
                      min={5}
                      max={1440}
                      defaultValue={15}
                    />
                  </label>
                  <button
                    type="submit"
                    className="iq-btn iq-primary"
                    disabled={pending}
                  >
                    Register feed
                  </button>
                </form>
              )}
              {!data.sources.length && (
                <p className="iq-empty">
                  No feeds are configured for this workspace.
                </p>
              )}
              {data.sources.map((source) => (
                <article className="iq-row" key={source.id}>
                  <div>
                    <h3>{source.name}</h3>
                    <small>
                      <span
                        className={
                          "iq-dot " + (source.enabled ? "resolved" : "")
                        }
                      >
                        {source.enabled ? "Active" : "Paused"}
                      </span>{" "}
                      ·{" "}
                      {source.last_success_at
                        ? formatTimestamp(source.last_success_at)
                        : "Awaiting first successful poll"}
                    </small>
                    {source.last_error && (
                      <p className="text-rose-600 dark:text-rose-300">
                        {source.last_error}
                      </p>
                    )}
                  </div>
                  {manager && (
                    <button
                      className="iq-btn"
                      disabled={pending}
                      onClick={() =>
                        mutate(() =>
                          httpClient.patch(`${base}/sources/${source.id}`, {
                            enabled: !source.enabled,
                          }),
                        )
                      }
                    >
                      {source.enabled ? "Pause feed" : "Resume feed"}
                    </button>
                  )}
                </article>
              ))}
            </section>
          )}
          {section === "watches" && (
            <section className="iq-section">
              <div className="iq-between">
                <h2>Watch rules</h2>
                {manager && (
                  <button
                    className={addingWatch ? "iq-btn" : "iq-btn iq-primary"}
                    aria-expanded={addingWatch}
                    onClick={() => setAddingWatch(!addingWatch)}
                  >
                    {addingWatch ? "Cancel" : "Add watch"}
                  </button>
                )}
              </div>
              {manager && addingWatch && (
                <form className="iq-form" onSubmit={createWatch}>
                  <label className="block text-sm">
                    Watch name
                    <input
                      name="name"
                      className={input}
                      required
                      minLength={2}
                      maxLength={120}
                    />
                  </label>
                  <label className="block text-sm">
                    Match all words in new or updated reports
                    <input
                      name="keywords"
                      className={input}
                      required
                      minLength={2}
                      maxLength={200}
                    />
                  </label>
                  <label className="block text-sm">
                    Priority
                    <select
                      name="priority"
                      className={input}
                      defaultValue="normal"
                    >
                      <option value="low">Low</option>
                      <option value="normal">Normal</option>
                      <option value="high">High</option>
                    </select>
                  </label>
                  <button
                    type="submit"
                    className="iq-btn iq-primary"
                    disabled={pending}
                  >
                    Create watch
                  </button>
                </form>
              )}
              {!data.watches.length && (
                <p className="iq-empty">No watch rules configured.</p>
              )}
              {data.watches.map((watch) => (
                <article key={watch.id} className="iq-row">
                  <div>
                    <h3>{watch.name}</h3>
                    <p>{watch.keywords}</p>
                    <small>
                      {watch.priority} priority ·{" "}
                      {watch.enabled ? "Active" : "Paused"}
                    </small>
                  </div>
                  {manager && (
                    <button
                      className="iq-btn"
                      disabled={pending}
                      onClick={() =>
                        mutate(() =>
                          httpClient.patch(`${base}/watches/${watch.id}`, {
                            enabled: !watch.enabled,
                          }),
                        )
                      }
                    >
                      {watch.enabled ? "Pause watch" : "Resume watch"}
                    </button>
                  )}
                </article>
              ))}
            </section>
          )}
          {section === "alerts" && (
            <section className="iq-section">
              <h2>Alerts</h2>
              {!data.alerts.length && (
                <p className="iq-empty">No matching reports yet.</p>
              )}
              {data.alerts.map((alert) => (
                <article key={alert.id} className="iq-row">
                  <div>
                    <h3>
                      <button onClick={() => openEvent(alert.event_id)}>
                        {data.watches.find(
                          (watch) => watch.id === alert.rule_id,
                        )?.name ?? "Open matched event"}{" "}
                        <ArrowRight size={16} />
                      </button>
                    </h3>
                    <p>{alert.matched_terms}</p>
                    <small>
                      {alert.priority} priority ·{" "}
                      {formatTimestamp(alert.last_matched_at)}
                    </small>
                  </div>
                  {alert.acknowledged_at ? (
                    <span className="iq-state resolved">Acknowledged</span>
                  ) : workspace && workspace.role !== "viewer" ? (
                    <button
                      className="iq-btn"
                      disabled={pending}
                      onClick={() =>
                        mutate(() =>
                          httpClient.post(
                            `${base}/alerts/${alert.id}/acknowledge`,
                          ),
                        )
                      }
                    >
                      Acknowledge
                    </button>
                  ) : (
                    <span className="iq-state open">New</span>
                  )}
                </article>
              ))}
            </section>
          )}
        </section>
      )}
      {preview && (
        <p className="iq-note">
          This preview uses fictional stories. Your workspace shows reports from
          approved feeds.
        </p>
      )}
    </div>
  );
}
