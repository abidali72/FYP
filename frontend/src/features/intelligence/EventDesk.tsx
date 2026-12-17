import {
  ArrowLeft,
  ArrowUpRight,
  ChevronRight,
  Clock3,
  Files,
  Search,
  SlidersHorizontal,
} from "lucide-react";
import { useState } from "react";
import { LoadingState } from "../../components/ui";
import { formatTimestamp } from "../../utils";
import {
  eventStates,
  safeSourceLink,
  type Incident,
  type Investigation,
} from "./intelligence";

function EventEvidence({
  detail,
  onChange,
  pending,
}: {
  detail: Investigation;
  onChange?: (state: string) => void;
  pending: boolean;
}) {
  const [timeline, setTimeline] = useState(false);
  const current = detail.event;
  return (
    <>
      <div className="iq-between">
        <span className={"iq-state " + current.state}>{current.state}</span>
        {onChange && (
          <select
            className="iq-select"
            aria-label="Investigation status"
            disabled={pending}
            value={current.state}
            onChange={(event) => onChange(event.target.value)}
          >
            {eventStates.map((state) => (
              <option key={state} value={state}>
                {state}
              </option>
            ))}
          </select>
        )}
      </div>
      <h2>{current.title}</h2>
      <div className="iq-evidence-tabs" role="group" aria-label="Evidence view">
        <button aria-pressed={!timeline} onClick={() => setTimeline(false)}>
          <Files size={16} />
          Source reports ({detail.report_count})
        </button>
        <button aria-pressed={timeline} onClick={() => setTimeline(true)}>
          <Clock3 size={16} />
          Timeline ({detail.revision_count})
        </button>
      </div>
      {timeline ? (
        <ol className="iq-timeline" aria-label="Evidence timeline">
          {detail.timeline.map((entry) => (
            <li key={entry.id}>
              <small>
                {formatTimestamp(entry.recorded_at)} · {entry.action}
              </small>
              <h3>{entry.title}</h3>
              {entry.summary && <p>{entry.summary}</p>}
            </li>
          ))}
          {!detail.timeline.length && <li>No changes recorded yet.</li>}
        </ol>
      ) : (
        <div className="iq-reports">
          {detail.reports.map((report) => {
            const url = safeSourceLink(report.url);
            return (
              <article key={report.id}>
                <small>
                  <b>{report.source_name}</b> ·{" "}
                  {formatTimestamp(report.published_at ?? report.first_seen_at)}
                </small>
                <h3>
                  {url ? (
                    <a href={url} target="_blank" rel="noreferrer">
                      {report.title}
                      <ArrowUpRight size={16} />
                    </a>
                  ) : (
                    report.title
                  )}
                </h3>
                {report.summary && <p>{report.summary}</p>}
              </article>
            );
          })}
          {!detail.reports.length && <p>No reports available yet.</p>}
        </div>
      )}
    </>
  );
}

export function EventDesk({
  events,
  selectedId,
  detail,
  onSelect,
  onChange,
  pending,
  failed,
}: {
  events: Incident[];
  selectedId: string | null;
  detail: Investigation | null;
  onSelect: (id: string | null) => void;
  onChange?: (state: string) => void;
  pending: boolean;
  failed: boolean;
}) {
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("");
  const filtered = events.filter(
    (item) =>
      (!status || item.state === status) &&
      item.title.toLowerCase().includes(search.trim().toLowerCase()),
  );
  return (
    <div className={"iq-desk" + (selectedId ? " iq-has-selection" : "")}>
      <div className="iq-list">
        <div className="iq-filters">
          <label>
            <Search size={17} />
            <input
              type="search"
              aria-label="Search events"
              placeholder="Search events"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </label>
          <label
            title="Filter by status"
            className={status ? "iq-filtered" : ""}
          >
            <SlidersHorizontal size={17} />
            <select
              value={status}
              aria-label="Filter by status"
              onChange={(e) => setStatus(e.target.value)}
            >
              <option value="">All statuses</option>
              {eventStates.map((state) => (
                <option key={state} value={state}>
                  {state}
                </option>
              ))}
            </select>
          </label>
        </div>
        {status && (
          <button className="iq-reset" onClick={() => setStatus("")}>
            {status} ×
          </button>
        )}
        <ul aria-label="Events">
          {filtered.map((record) => (
            <li key={record.id}>
              <button
                className="iq-event"
                aria-current={record.id === (selectedId ?? events[0]?.id)}
                onClick={() => onSelect(record.id)}
              >
                <span>
                  <strong>{record.title}</strong>
                  <small>
                    <span className={"iq-dot " + record.state}>
                      {record.state}
                    </span>{" "}
                    · {formatTimestamp(record.updated_at)}
                  </small>
                </span>
                <ChevronRight size={17} />
              </button>
            </li>
          ))}
        </ul>
        {!filtered.length && (
          <p className="iq-empty">
            No matching events.{" "}
            <button
              onClick={() => {
                setSearch("");
                setStatus("");
              }}
            >
              Clear filters
            </button>
          </p>
        )}
      </div>
      <section className="iq-detail" aria-label="Event details">
        <button className="iq-back" onClick={() => onSelect(null)}>
          <ArrowLeft size={16} /> All events
        </button>
        {detail ? (
          <EventEvidence
            key={detail.event.id}
            detail={detail}
            pending={pending}
            onChange={onChange}
          />
        ) : failed ? (
          <p>Could not load this event.</p>
        ) : (
          <LoadingState title="Loading event evidence" />
        )}
      </section>
    </div>
  );
}
