import {
  ArrowRight,
  ArrowUpRight,
  ChartColumn,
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
import computer from "../../assets/workspace-computer.webp";
import {
  ActivityTimelineChart,
  DistributionBarList,
  DonutChart,
  ErrorAlert,
  LoadingState,
  RiskTierBadge,
  type ActivityDayBucket,
  type DistributionBarItem,
} from "../../components/ui";
import { useDashboardTelemetry } from "../../hooks";
import { listAnalyses } from "../../services";
import type { AnalysisHistoryItem } from "../../types";
import {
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
  const [start, setStart] = useState(0);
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
        setStart(0);
        setData({
          total,
          text,
          url,
          imageOnly,
          meme,
          screenshot,
          video,
          imageTotal: imageOnly + meme + screenshot,
          recent: items.slice(0, 6),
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
      <div className="aw-intro">
        <div>
          <p className="aw-kicker">Overview</p>
          <h1>
            Your <em>workspace.</em>
          </h1>
          <p className="aw-lede">
            Start a new check, revisit your reports and see which models are
            available.
          </p>
          <div className="ws-actions">
            <Link to="/analyze">
              New analysis
              <ArrowRight size={18} />
            </Link>
            <button disabled={busy} onClick={refresh} aria-label="Refresh">
              <RefreshCw size={16} className={busy ? "animate-spin" : ""} />
              {busy ? "Refreshing" : "Refresh"}
            </button>
          </div>
        </div>
        <img src={computer} alt="" width="900" height="486" />
      </div>

      <nav className="ws-tools ws-panel" aria-label="Analysis tools">
        {tools.map(({ mode, label, icon: Icon, copy }) => (
          <Link to={"/analyze?mode=" + mode} key={mode}>
            <span>
              <Icon size={21} />
            </span>
            <ArrowUpRight size={18} />
            <strong>{label} analysis</strong>
            <small>{copy}</small>
          </Link>
        ))}
      </nav>

      {error && (
        <ErrorAlert
          title="Couldn't load analysis counts"
          error={error}
          onRetry={loadDashboard}
        />
      )}
      {data && data.total > 0 && (
        <dl className="ws-counts" aria-label="Analysis totals">
          {[
            ["Total analyses", data.total],
            ["Text analyses", data.text],
            ["URL analyses", data.url],
            ["Image analyses", data.imageTotal],
            ["Video analyses", data.video],
          ].map(([name, value]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      )}

      <div className="ws-row">
        <section className="ws-panel ws-recent">
          <header>
            <h2>Recent analyses</h2>
            <Link to="/history">
              All history <ArrowRight size={16} />
            </Link>
          </header>
          {!data ? (
            loading ? (
              <LoadingState title="Loading analyses" />
            ) : (
              <p className="ws-note">Recent analyses are unavailable.</p>
            )
          ) : data.recent.length === 0 ? (
            <div className="ws-empty">
              <span>
                <Files size={29} />
              </span>
              <h3>
                {data.total === 0 ? "No analyses yet" : "No recent activity"}
              </h3>
              <p>
                Your latest reports will appear here after your first check.
              </p>
              <Link to="/results">
                Explore a sample report <ArrowRight size={16} />
              </Link>
            </div>
          ) : (
            <>
              <ul>
                {data.recent.slice(start, start + 3).map((item) => (
                  <RecentReport key={item.analysis_id} item={item} />
                ))}
              </ul>
              {data.recent.length > 3 && (
                <div className="ws-pagination">
                  <span aria-live="polite">
                    {start + 1}–{Math.min(start + 3, data.recent.length)} of{" "}
                    {data.recent.length} recent reports
                  </span>
                  <button
                    aria-label="Previous recent reports"
                    disabled={start === 0}
                    onClick={() => setStart(0)}
                  >
                    <ChevronLeft size={17} />
                  </button>
                  <button
                    aria-label="Next recent reports"
                    disabled={start + 3 >= data.recent.length}
                    onClick={() => setStart(3)}
                  >
                    <ChevronRight size={17} />
                  </button>
                </div>
              )}
            </>
          )}
        </section>
        <WorkspaceStatus />
      </div>

      {data && data.total > 0 && (
        <section className="ws-panel ws-insights">
          <header>
            <h2>Analysis activity</h2>
            <p>All time</p>
          </header>
          <div className="ws-activity">
            <dl>
              {Object.entries({
                Completed: data.completedCount,
                Partial: data.partialCount,
                Failed: data.failedCount,
              }).map(([label, n]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>
                    {n} {n === 1 ? "run" : "runs"}
                  </dd>
                </div>
              ))}
            </dl>
            <div>
              <p className="ws-note">
                Seven days ending with the latest analysis (UTC)
                {data.total > data.sampleCount
                  ? ` · Based on the latest ${data.sampleCount} records`
                  : ""}
              </p>
              <ActivityTimelineChart
                buckets={data.activityBuckets}
                ariaLabel="7-day analysis activity"
              />
            </div>
          </div>
          <div className="ws-breakdowns">
            <div>
              <h3>Content types</h3>
              <div className="ws-distribution">
                <DonutChart
                  segments={contentTypeBars}
                  total={data.total}
                  ariaLabel="Content type distribution"
                />
                <DistributionBarList
                  items={contentTypeBars}
                  total={data.total}
                  ariaLabel="Content type breakdown"
                />
              </div>
            </div>
            <div>
              <h3>Risk levels</h3>
              {data.classificationCounts ? (
                <DistributionBarList
                  items={classificationBars}
                  total={data.total}
                  ariaLabel="Classification distribution"
                />
              ) : (
                <p className="ws-note">Breakdown unavailable.</p>
              )}
            </div>
          </div>
        </section>
      )}
      {data && data.total === 0 && (
        <div className="ws-foot">
          <span>
            <ChartColumn size={17} /> <span>Total analyses</span> <b>0</b>
          </span>
          <Link to="/about">
            How analysis works <ArrowUpRight size={15} />
          </Link>
        </div>
      )}
    </div>
  );
}

function RecentReport({ item }: { item: AnalysisHistoryItem }) {
  const score = item.overall_risk_score;
  return (
    <li>
      <Link
        className="ws-report"
        to={"/results/" + encodeURIComponent(item.analysis_id)}
      >
        <span className="ws-meta">
          <b>{item.input_type}</b>
          <span>{item.status}</span>
          <time dateTime={item.created_at}>
            {formatTimestamp(item.created_at)}
          </time>
        </span>
        <strong>{item.title_or_snippet || item.analysis_id}</strong>
        <span className="ws-meta">
          <RiskTierBadge tier={item.risk_tier} />
          <span>
            Credibility{" "}
            {score === null ? "Unavailable" : formatScorePercent(1 - score)}
          </span>
          <span>Risk {formatScorePercent(score)}</span>
        </span>
        <ChevronRight size={17} />
      </Link>
    </li>
  );
}
