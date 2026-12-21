import {
  ArrowRight,
  ArrowUpRight,
  Search,
  SlidersHorizontal,
  ChevronLeft,
  ChevronRight,
  FileText,
  Files,
  Film,
  Image as ImageIcon,
  Link2,
  RefreshCw,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AnalysisStart } from "../analysis/AnalysisStart";
import computer from "../../assets/workspace-computer.webp";
import {
  ActivityTimelineChart,
  DistributionBarList,
  DonutChart,
  ErrorAlert,
  LoadingState,
  type ActivityDayBucket,
  type DistributionBarItem,
} from "../../components/ui";
import { useDashboardTelemetry } from "../../hooks";
import { listAnalyses } from "../../services";
import type { AnalysisHistoryItem } from "../../types";
import {
  formatRiskTierLabel,
  formatScorePercent,
  formatTimestamp,
  isRequestCanceled,
  normalizeApiError,
  type NormalizedApiError,
} from "../../utils";
import { WorkspaceStatus } from "./WorkspaceStatus";

const tools = [
  {
    mode: "text",
    label: "Text",
    icon: FileText,
    copy: "Check a claim or article",
  },
  { mode: "url", label: "URL", icon: Link2, copy: "Review a webpage" },
  {
    mode: "image",
    label: "Image",
    icon: ImageIcon,
    copy: "Inspect a photo or screenshot",
  },
  { mode: "video", label: "Video", icon: Film, copy: "Examine video frames" },
] as const;

interface ClassificationCounts {
  low: number;
  moderate: number;
  high: number;
  inconclusive: number;
  unscored: number;
}

interface DashboardStateData {
  total: number;
  text: number;
  imageTotal: number;
  imageOnly: number;
  meme: number;
  screenshot: number;
  video: number;
  url: number;
  recent: AnalysisHistoryItem[];
  sampleCount: number;
  completedCount: number;
  partialCount: number;
  failedCount: number;
  activityBuckets: ActivityDayBucket[];
  classificationCounts: ClassificationCounts | null;
}

const UTC_DAY_FORMATTER = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  timeZone: "UTC",
});

function buildActivityBuckets(
  items: AnalysisHistoryItem[],
): ActivityDayBucket[] {
  if (items.length === 0) {
    return [];
  }

  let latestMs = -Infinity;
  const perDay = new Map<
    string,
    { total: number; completed: number; partial: number; failed: number }
  >();

  for (const item of items) {
    const parsed = Date.parse(item.created_at);
    if (Number.isNaN(parsed)) {
      continue;
    }
    if (parsed > latestMs) {
      latestMs = parsed;
    }
    const dayKey = new Date(parsed).toISOString().slice(0, 10);
    const entry = perDay.get(dayKey) ?? {
      total: 0,
      completed: 0,
      partial: 0,
      failed: 0,
    };
    entry.total += 1;
    if (item.status === "completed") {
      entry.completed += 1;
    } else if (item.status === "partial") {
      entry.partial += 1;
    } else if (item.status === "failed") {
      entry.failed += 1;
    }
    perDay.set(dayKey, entry);
  }

  if (!Number.isFinite(latestMs)) {
    return [];
  }

  const anchorDate = new Date(
    new Date(latestMs).toISOString().slice(0, 10) + "T00:00:00Z",
  );
  const buckets: ActivityDayBucket[] = [];
  for (let offset = 6; offset >= 0; offset -= 1) {
    const day = new Date(anchorDate.getTime() - offset * 86_400_000);
    const dateKey = day.toISOString().slice(0, 10);
    const counts = perDay.get(dateKey) ?? {
      total: 0,
      completed: 0,
      partial: 0,
      failed: 0,
    };
    buckets.push({
      dateKey,
      label: UTC_DAY_FORMATTER.format(day),
      ...counts,
    });
  }
  return buckets;
}

function summarizeClassificationFromItems(
  items: AnalysisHistoryItem[],
): ClassificationCounts {
  const counts: ClassificationCounts = {
    low: 0,
    moderate: 0,
    high: 0,
    inconclusive: 0,
    unscored: 0,
  };
  for (const item of items) {
    if (item.risk_tier === "low") {
      counts.low += 1;
    } else if (item.risk_tier === "moderate") {
      counts.moderate += 1;
    } else if (item.risk_tier === "high") {
      counts.high += 1;
    } else if (item.risk_tier === "inconclusive") {
      counts.inconclusive += 1;
    } else {
      counts.unscored += 1;
    }
  }
  return counts;
}

export function OverviewDashboardFeature() {
  const telemetry = useDashboardTelemetry();
  const connectionState = telemetry?.connectionState ?? "offline";

  const [data, setData] = useState<DashboardStateData | null>(null);
  const [loading, setLoading] = useState(true);
  const [breakdown, setBreakdown] = useState<"types" | "risk">("types");
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadDashboard = useCallback(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError(null);

    void (async () => {
      try {
        const allRes = await listAnalyses(
          { page: 1, page_size: 100 },
          controller.signal,
        );
        if (controller.signal.aborted) return;
        const { items, total } = allRes;
        const complete = items.length >= total;
        const countType = async (
          input_type: AnalysisHistoryItem["input_type"],
        ) =>
          complete
            ? items.filter((item) => item.input_type === input_type).length
            : (
                await listAnalyses(
                  { page: 1, page_size: 1, input_type },
                  controller.signal,
                )
              ).total;
        const [text, url, imageOnly, meme, screenshot, video] =
          await Promise.all(
            (
              ["text", "url", "image", "meme", "screenshot", "video"] as const
            ).map(countType),
          );
        if (controller.signal.aborted) return;
        let classificationCounts: ClassificationCounts | null = complete
          ? summarizeClassificationFromItems(items)
          : null;
        if (!complete && items.length) {
          const [low, moderate, high, inconclusive] = await Promise.all(
            (["low", "moderate", "high", "inconclusive"] as const).map(
              async (risk_tier) =>
                (
                  await listAnalyses(
                    { page: 1, page_size: 1, risk_tier },
                    controller.signal,
                  )
                ).total,
            ),
          );
          const unscored = total - low - moderate - high - inconclusive;
          if (unscored >= 0)
            classificationCounts = {
              low,
              moderate,
              high,
              inconclusive,
              unscored,
            };
        }
        if (controller.signal.aborted) return;
        const [completedCount, partialCount, failedCount] = await Promise.all(
          (["completed", "partial", "failed"] as const).map(async (status) =>
            complete
              ? items.filter((item) => item.status === status).length
              : (
                  await listAnalyses(
                    { page: 1, page_size: 1, status },
                    controller.signal,
                  )
                ).total,
          ),
        );
        if (controller.signal.aborted) return;
        setData({
          total,
          text,
          url,
          imageOnly,
          meme,
          screenshot,
          video,
          imageTotal: imageOnly + meme + screenshot,
          recent: items,
          sampleCount: items.length,
          completedCount,
          partialCount,
          failedCount,
          activityBuckets: buildActivityBuckets(items),
          classificationCounts,
        });
        setLoading(false);
      } catch (err: unknown) {
        if (!isRequestCanceled(err) && !controller.signal.aborted) {
          setError(normalizeApiError(err));
          setLoading(false);
        }
      }
    })();
  }, []);

  useEffect(() => {
    loadDashboard();
    return () => {
      abortRef.current?.abort();
    };
  }, [loadDashboard]);

  const contentTypeBars: DistributionBarItem[] =
    data && data.total > 0
      ? [
          {
            id: "text",
            label: "Text",
            count: data.text,
            tone: "cobalt",
          },
          {
            id: "image",
            label: "Image",
            count: data.imageOnly,
            tone: "sky",
          },
          {
            id: "meme",
            label: "Meme",
            count: data.meme,
            tone: "stone",
          },
          {
            id: "screenshot",
            label: "Screenshot",
            count: data.screenshot,
            tone: "slate",
          },
          {
            id: "video",
            label: "Video",
            count: data.video,
            tone: "amber",
          },
          {
            id: "url",
            label: "URL",
            count: data.url,
            tone: "emerald",
          },
        ]
      : [];

  const classificationBars: DistributionBarItem[] =
    data && data.classificationCounts && data.total > 0
      ? [
          {
            id: "low",
            label: "Low risk",
            count: data.classificationCounts.low,
            tone: "emerald",
          },
          {
            id: "moderate",
            label: "Moderate risk",
            count: data.classificationCounts.moderate,
            tone: "amber",
          },
          {
            id: "high",
            label: "High risk",
            count: data.classificationCounts.high,
            tone: "rose",
          },
          {
            id: "inconclusive",
            label: "Inconclusive",
            count: data.classificationCounts.inconclusive,
            tone: "slate",
          },
          ...(data.classificationCounts.unscored > 0
            ? [
                {
                  id: "unscored",
                  label: "Not scored",
                  count: data.classificationCounts.unscored,
                  tone: "teal" as const,
                },
              ]
            : []),
        ]
      : [];

  const busy = loading || connectionState === "checking";
  const refresh = () => {
    telemetry?.refresh();
    loadDashboard();
  };

  return (
    <div className="ws">
      <WorkspaceStart />
      <nav className="ws-tools" aria-label="Analysis tools">
        {tools.map(({ mode, label, icon: Icon, copy }) => {
          const count = data?.[mode === "image" ? "imageTotal" : mode];
          return (
            <Link key={mode} to={"/analyze?mode=" + mode} className="ws-panel">
              <span className="ws-icon">
                <Icon size={20} aria-hidden="true" />
              </span>
              <span>
                <strong>{label} analysis</strong>
                {data?.total && count != null ? (
                  <small>
                    <b>{count.toLocaleString()}</b>{" "}
                    {count === 1 ? "report" : "reports"}
                  </small>
                ) : (
                  <small>{copy}</small>
                )}
              </span>
              <ArrowUpRight size={17} aria-hidden="true" />
            </Link>
          );
        })}
      </nav>

      {error && (
        <ErrorAlert
          title="Couldn't refresh the workspace"
          error={error}
          onRetry={loadDashboard}
        />
      )}
      <div className="ws-row">
        <section
          className="ws-panel ws-recent"
          aria-labelledby="ws-recent-heading"
        >
          <header>
            <h2 id="ws-recent-heading">Recent analyses</h2>
            <div className="ws-actions">
              <button
                className="ws-square"
                disabled={busy}
                onClick={refresh}
                aria-label="Refresh"
                title="Refresh workspace"
              >
                <RefreshCw size={16} className={busy ? "animate-spin" : ""} />
              </button>
              <Link to="/history">
                All history <ArrowRight size={16} />
              </Link>
            </div>
          </header>
          {!data ? (
            loading ? (
              <LoadingState title="Loading analyses" />
            ) : (
              <p className="ws-note">Recent analyses are unavailable.</p>
            )
          ) : data.recent.length === 0 ? (
            <div className="ws-empty">
              <span className="ws-icon">
                <Files size={27} />
              </span>
              <h3>
                {data.total === 0 ? "No analyses yet" : "No recent activity"}
              </h3>
              <p>Your reports will appear here after your first check.</p>
              <Link to="/results">
                Explore a sample report <ArrowRight size={16} />
              </Link>
            </div>
          ) : (
            <RecentReports items={data.recent} total={data.total} />
          )}
        </section>

        {data && data.total > 0 ? (
          <section
            className="ws-panel ws-activity"
            aria-label="Analysis activity"
          >
            <header>
              <h2>Analysis activity</h2>
              <small>All time</small>
            </header>
            <dl>
              <div>
                <dt>Total analyses</dt>
                <dd>{data.total.toLocaleString()}</dd>
              </div>
              <div>
                <dt>Completed</dt>
                <dd>{data.completedCount.toLocaleString()}</dd>
              </div>
              <div>
                <dt>Partial</dt>
                <dd>{data.partialCount.toLocaleString()}</dd>
              </div>
              <div>
                <dt>Failed</dt>
                <dd>{data.failedCount.toLocaleString()}</dd>
              </div>
            </dl>
            {data.activityBuckets.length > 0 ? (
              <>
                <div className="ws-chart-label">
                  <span>7 days to {data.activityBuckets[6].label}</span>
                  <span>UTC</span>
                </div>
                <ActivityTimelineChart
                  buckets={data.activityBuckets}
                  ariaLabel="7-day analysis activity"
                />
                {data.total > data.sampleCount && (
                  <p className="ws-caption">
                    Chart based on the latest {data.sampleCount} reports.
                  </p>
                )}
              </>
            ) : (
              <p className="ws-note">No dated activity available.</p>
            )}
          </section>
        ) : (
          <WorkspaceStatus />
        )}
      </div>
      {data && data.total > 0 && (
        <div className="ws-row">
          <section
            className="ws-panel ws-insights"
            aria-label="Report breakdown"
          >
            <header>
              <h2>Breakdown</h2>
              <div className="ws-switch" role="group" aria-label="Breakdown by">
                <button
                  aria-pressed={breakdown === "types"}
                  onClick={() => setBreakdown("types")}
                >
                  Content types
                </button>
                <button
                  aria-pressed={breakdown === "risk"}
                  onClick={() => setBreakdown("risk")}
                >
                  Risk levels
                </button>
              </div>
            </header>
            {breakdown === "types" ? (
              <div className="ws-distribution">
                <DonutChart
                  segments={contentTypeBars}
                  total={data.total}
                  size={160}
                  ariaLabel="Content type distribution"
                />
                <DistributionBarList
                  items={contentTypeBars}
                  total={data.total}
                  ariaLabel="Content type breakdown"
                />
              </div>
            ) : data.classificationCounts ? (
              <div className="ws-risk-breakdown">
                <p className="ws-note">Model risk across all reports</p>
                <DistributionBarList
                  items={classificationBars}
                  total={data.total}
                  ariaLabel="Classification distribution"
                />
              </div>
            ) : (
              <p className="ws-note">Breakdown unavailable.</p>
            )}
          </section>
          <WorkspaceStatus />
        </div>
      )}
      {data?.total === 0 && (
        <div className="ws-foot">
          <span>
            Total analyses <b>0</b>
          </span>
          <Link to="/about">
            How analysis works <ArrowUpRight size={15} />
          </Link>
        </div>
      )}
    </div>
  );
}

function WorkspaceStart() {
  return (
    <section className="ws-hero" aria-label="New analysis">
      <div>
        <p className="aw-kicker">Overview</p>
        <h1>
          Your <em>workspace.</em>
        </h1>
        <AnalysisStart variant="workspace" />
      </div>
      <img src={computer} alt="" width="900" height="486" />
    </section>
  );
}

const PAGE_SIZE = 4;

function RecentReports({
  items,
  total,
}: {
  items: AnalysisHistoryItem[];
  total: number;
}) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("");
  const [page, setPage] = useState(0);
  const query = search.trim().toLowerCase();
  const matches = items.filter((item) => {
    const title = item.title_or_snippet || "";
    const status =
      filter === "high"
        ? item.risk_tier === "high"
        : !filter || item.status === filter;
    return (
      status &&
      [title, item.input_type, item.analysis_id].some((value) =>
        value.toLowerCase().includes(query),
      )
    );
  });
  const start =
    Math.min(page, Math.max(0, Math.ceil(matches.length / PAGE_SIZE) - 1)) *
    PAGE_SIZE;
  const shown = matches.slice(start, start + PAGE_SIZE);
  return (
    <>
      <div className="ws-controls">
        <label className="ws-search">
          <Search size={16} aria-hidden="true" />
          <input
            type="search"
            aria-label="Search recent reports"
            placeholder="Search recent reports"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
          />
        </label>
        <label className="ws-filter">
          <SlidersHorizontal size={15} aria-hidden="true" />
          <select
            aria-label="Filter recent reports"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
              setPage(0);
            }}
          >
            <option value="">All reports</option>
            <option value="high">High risk</option>
            <option value="completed">Completed</option>
            <option value="partial">Partial</option>
            <option value="failed">Failed</option>
          </select>
        </label>
      </div>
      {shown.length ? (
        <ul>
          {shown.map((item) => (
            <RecentReport key={item.analysis_id} item={item} />
          ))}
        </ul>
      ) : (
        <div className="ws-empty">
          <h3>No matching reports</h3>
          <button
            onClick={() => {
              setFilter("");
              setSearch("");
              setPage(0);
            }}
          >
            Clear filters
          </button>
        </div>
      )}
      <div className="ws-pagination">
        <span aria-live="polite">
          {matches.length
            ? `${start + 1}–${start + shown.length} of ${matches.length} ${matches.length === 1 ? "report" : "reports"}`
            : "0 matches"}
          {items.length < total && ` · Latest ${items.length} only`}
        </span>
        {matches.length > PAGE_SIZE && (
          <>
            <button
              className="ws-square"
              aria-label="Previous recent reports"
              disabled={!start}
              onClick={() => setPage(start / PAGE_SIZE - 1)}
            >
              <ChevronLeft size={17} />
            </button>
            <button
              className="ws-square"
              aria-label="Next recent reports"
              disabled={start + PAGE_SIZE >= matches.length}
              onClick={() => setPage(start / PAGE_SIZE + 1)}
            >
              <ChevronRight size={17} />
            </button>
          </>
        )}
      </div>
    </>
  );
}

function RecentReport({ item }: { item: AnalysisHistoryItem }) {
  const score = item.overall_risk_score;
  const type = item.input_type;
  const Icon = tools.find((tool) => tool.mode === type)?.icon ?? ImageIcon;
  const scored = score != null && item.status !== "failed";
  return (
    <li>
      <Link
        className="ws-report"
        to={"/results/" + encodeURIComponent(item.analysis_id)}
      >
        <span className="ws-icon">
          <Icon size={17} aria-hidden="true" />
        </span>
        <span className="ws-title">
          <strong dir="auto">
            {item.title_or_snippet || "Untitled report"}
          </strong>
          <span className="ws-meta">
            <b>{type}</b>
            <time dateTime={item.created_at}>
              {formatTimestamp(item.created_at)}
            </time>
            {item.status !== "completed" && <span>{item.status}</span>}
          </span>
        </span>
        <span
          className="ws-score"
          data-tier={scored ? item.risk_tier : undefined}
        >
          {scored ? (
            <>
              <span>
                {item.risk_tier && item.risk_tier !== "inconclusive"
                  ? formatRiskTierLabel(item.risk_tier)
                  : "Model risk"}{" "}
                · {formatScorePercent(score, 0)}
              </span>
              <meter aria-label="Model risk" value={score} min="0" max="1" />
            </>
          ) : item.status === "failed" ? (
            "No result"
          ) : (
            "No model score"
          )}
        </span>
        <ChevronRight size={16} aria-hidden="true" />
      </Link>
    </li>
  );
}
