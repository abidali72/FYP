import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ClipboardList,
  Files,
  History,
  Layers,
  NotebookText,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import clipboard from "../assets/results-clipboard.webp";
import { SampleReport } from "../features/results/SampleReport";
import "./AnalysisResultsPage.css";
import { Button, ErrorAlert, ErrorState, LoadingState } from "../components/ui";
import { AnalysisReportView } from "../features/results/AnalysisReportView";
import { useAnalysisSession } from "../hooks";
import { deleteAnalysis, getAnalysis, listAnalyses } from "../services";
import type { AnalysisHistoryItem, AnalysisResponse } from "../types";
import {
  formatTimestamp,
  isRequestCanceled,
  normalizeApiError,
  type NormalizedApiError,
} from "../utils";

function openSection(id: string) {
  const section = document.getElementById(id);
  if (section instanceof HTMLDetailsElement) section.open = true;
}

export function AnalysisResultsPage() {
  const { analysisId } = useParams<{ analysisId?: string }>();
  const navigate = useNavigate();
  const {
    recentResponses,
    latestResponse,
    getCachedAnalysis,
    recordAnalysis,
    removeCachedAnalysis,
  } = useAnalysisSession();

  const [report, setReport] = useState<AnalysisResponse | null>(() =>
    analysisId ? (getCachedAnalysis(analysisId) ?? null) : latestResponse,
  );
  const [recentItems, setRecentItems] = useState<AnalysisHistoryItem[]>([]);
  const [loading, setLoading] = useState(!report);
  const [refreshing, setRefreshing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const [deleteError, setDeleteError] = useState<NormalizedApiError | null>(
    null,
  );
  const activeAbortRef = useRef<AbortController | null>(null);

  const fetchById = useCallback(
    (
      targetId: string,
      options?: { signal?: AbortSignal; forceRefresh?: boolean },
    ) => {
      const forceRefresh = options?.forceRefresh ?? false;
      if (!forceRefresh) {
        const cached = getCachedAnalysis(targetId);
        if (cached) {
          setReport(cached);
          setLoading(false);
          setError(null);
          return;
        }
      }

      if (forceRefresh) {
        setRefreshing(true);
      } else {
        setReport(null);
        setLoading(true);
      }
      setError(null);
      setDeleteError(null);

      void (async () => {
        try {
          const data = await getAnalysis(targetId, options?.signal);
          if (!options?.signal?.aborted) {
            recordAnalysis(data);
            setReport(data);
            setLoading(false);
            setRefreshing(false);
          }
        } catch (err: unknown) {
          if (!isRequestCanceled(err) && !options?.signal?.aborted) {
            setError(normalizeApiError(err));
            setLoading(false);
            setRefreshing(false);
          }
        }
      })();
    },
    [getCachedAnalysis, recordAnalysis],
  );

  const loadLatestFromHistory = useCallback(
    (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      setDeleteError(null);

      void (async () => {
        try {
          const history = await listAnalyses(
            { page: 1, page_size: 10 },
            signal,
          );
          if (signal?.aborted) {
            return;
          }
          setRecentItems(history.items);
          if (history.items.length > 0) {
            const first = await getAnalysis(
              history.items[0].analysis_id,
              signal,
            );
            if (!signal?.aborted) {
              recordAnalysis(first);
              setReport(first);
            }
          } else {
            setReport(null);
          }
          setLoading(false);
        } catch (err: unknown) {
          if (!isRequestCanceled(err) && !signal?.aborted) {
            setError(normalizeApiError(err));
            setLoading(false);
          }
        }
      })();
    },
    [recordAnalysis],
  );

  useEffect(() => {
    setConfirmingDelete(false);
    setDeleteError(null);
    setRefreshing(false);
  }, [analysisId]);

  useEffect(() => {
    activeAbortRef.current?.abort();
    const controller = new AbortController();
    activeAbortRef.current = controller;

    if (analysisId) {
      fetchById(analysisId, { signal: controller.signal });
    } else if (latestResponse) {
      setReport(latestResponse);
      setLoading(false);
      setError(null);
    } else {
      loadLatestFromHistory(controller.signal);
    }

    return () => activeAbortRef.current?.abort();
  }, [analysisId, fetchById, latestResponse, loadLatestFromHistory]);

  // Loading the latest saved report already supplies the history picker.
  const needsHistory =
    Boolean(analysisId || latestResponse) && !recentItems.length;
  useEffect(() => {
    if (!needsHistory) return;
    const controller = new AbortController();
    void (async () => {
      try {
        const history = await listAnalyses(
          { page: 1, page_size: 10 },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setRecentItems(history.items);
        }
      } catch {
        // Ignore background picker refresh errors when viewing a cached report.
      }
    })();
    return () => controller.abort();
  }, [needsHistory]);

  useEffect(() => {
    if (!confirmingDelete) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !deleting) {
        setConfirmingDelete(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [confirmingDelete, deleting]);

  const handleRefresh = () => {
    const targetId = analysisId ?? report?.analysis_id;
    if (targetId) {
      activeAbortRef.current?.abort();
      const controller = new AbortController();
      activeAbortRef.current = controller;
      fetchById(targetId, {
        signal: controller.signal,
        forceRefresh: !!report,
      });
      return;
    }
    activeAbortRef.current?.abort();
    const controller = new AbortController();
    activeAbortRef.current = controller;
    loadLatestFromHistory(controller.signal);
  };

  const handleConfirmDelete = async () => {
    if (!report) {
      return;
    }
    const targetId = report.analysis_id;
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteAnalysis(targetId);
      removeCachedAnalysis(targetId);
      setRecentItems((prev) =>
        prev.filter((item) => item.analysis_id !== targetId),
      );
      setConfirmingDelete(false);
      if (analysisId) {
        navigate("/history");
      } else {
        setReport(null);
      }
    } catch (err: unknown) {
      if (!isRequestCanceled(err)) {
        setDeleteError(normalizeApiError(err));
        setConfirmingDelete(false);
      }
    } finally {
      setDeleting(false);
    }
  };

  const pickerOptions = useMemo(() => {
    const map = new Map<string, string>();
    if (report) {
      map.set(
        report.analysis_id,
        `${report.input_type} · ${report.analysis_id.slice(0, 8)}`,
      );
    }
    for (const r of recentResponses) {
      if (!map.has(r.analysis_id)) {
        map.set(
          r.analysis_id,
          `${r.input_type} · ${r.analysis_id.slice(0, 8)}`,
        );
      }
    }
    for (const item of recentItems) {
      map.set(
        item.analysis_id,
        `${item.input_type} · ${
          item.title_or_snippet
            ? item.title_or_snippet.slice(0, 36)
            : item.analysis_id.slice(0, 8)
        }`,
      );
    }
    return Array.from(map.entries());
  }, [recentItems, recentResponses, report]);

  const showSample = !loading && !error && !report;
  return (
    <div className="rp-page">
      <div className={report ? "aw-intro rp-compact" : "aw-intro"}>
        <div>
          <div>
            <p className="aw-kicker">Verification report</p>
            <h1>
              Analysis <em>results.</em>
            </h1>
            {showSample && (
              <p className="aw-lede">
                No saved reports yet. Explore the sample below or run an
                analysis to see your own results.
              </p>
            )}
          </div>
          <div className="rp-actions">
            <Link to="/analyze">
              <span>New analysis</span>
              <ArrowRight size={18} />
            </Link>
            <Link to="/history">
              <History size={17} />
              Open history
            </Link>
          </div>
        </div>
        {!report && <img src={clipboard} width="900" height="500" alt="" />}
      </div>
      {(pickerOptions.length > 0 || report) && (
        <div className="rp-tools">
          {pickerOptions.length > 0 && (
            <label>
              <ClipboardList size={18} />
              <select
                aria-label="Switch saved analysis report"
                value={report?.analysis_id ?? ""}
                disabled={deleting}
                onChange={(e) => {
                  if (e.target.value)
                    navigate(`/results/${encodeURIComponent(e.target.value)}`);
                }}
              >
                {!report && (
                  <option value="" disabled>
                    Choose a report
                  </option>
                )}
                {pickerOptions.map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </label>
          )}
          {report && (
            <>
              <button
                type="button"
                aria-label="Refresh"
                title="Refresh"
                disabled={refreshing || deleting}
                onClick={handleRefresh}
              >
                <RefreshCw
                  className={refreshing ? "animate-spin" : ""}
                  size={16}
                />
                <span>{refreshing ? "Refreshing" : "Refresh"}</span>
              </button>
              <button
                type="button"
                title="Delete report"
                aria-label={`Delete report ${report.analysis_id}`}
                disabled={refreshing || deleting}
                onClick={() => setConfirmingDelete(true)}
              >
                <Trash2 size={16} />
                <span>Delete</span>
              </button>
            </>
          )}
        </div>
      )}
      {deleteError && (
        <ErrorAlert
          title="Couldn't delete analysis"
          error={deleteError}
          className="mb-4"
        />
      )}
      {loading && <LoadingState title="Loading analysis results" />}
      {!loading && error && (
        <ErrorState
          title="Couldn't load analysis results"
          error={error}
          onRetry={handleRefresh}
        />
      )}
      {showSample && <SampleReport />}
      {!loading && !error && report && (
        <div className="aw-report rp-report">
          <nav aria-label="Report sections">
            <a href="#assessment">
              <ClipboardList size={16} />
              Assessment
            </a>
            {report.status !== "failed" &&
              (report.results.verification ||
                report.results.url_extraction) && (
                <a href="#report-evidence">
                  <Files size={16} />
                  Evidence
                </a>
              )}
            <a
              href="#report-modules"
              onClick={() => openSection("report-modules")}
            >
              <Layers size={16} />
              Modules
            </a>
            <a href="#report-notes" onClick={() => openSection("report-notes")}>
              <NotebookText size={16} />
              Notes
            </a>
          </nav>
          <AnalysisReportView
            key={report.analysis_id}
            response={report}
            standalone
          />
        </div>
      )}
      {confirmingDelete && report && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-ink/50 p-4"
          role="presentation"
        >
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="confirm-report-delete-title"
            aria-describedby="confirm-report-delete-desc"
            className="w-full max-w-md rounded-2xl border border-border-subtle bg-surface p-6 shadow-lg"
          >
            <div className="flex items-start gap-3">
              <AlertTriangle
                className="mt-0.5 h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400"
                aria-hidden="true"
              />
              <div className="min-w-0 space-y-2">
                <h4
                  id="confirm-report-delete-title"
                  className="text-sm font-semibold text-ink"
                >
                  Delete analysis report?
                </h4>
                <p
                  id="confirm-report-delete-desc"
                  className="break-words text-sm leading-relaxed text-ink-secondary"
                >
                  This will permanently remove report{" "}
                  <span className="font-mono font-medium text-ink">
                    {report.analysis_id}
                  </span>{" "}
                  ({report.input_type} ·{" "}
                  {formatTimestamp(report.completed_at ?? report.created_at)}).
                </p>
              </div>
            </div>

            <div className="mt-5 flex justify-end gap-2">
              <Button
                type="button"
                variant="outline"
                autoFocus
                size="sm"
                disabled={deleting}
                onClick={() => setConfirmingDelete(false)}
              >
                Cancel
              </Button>
              <Button
                type="button"
                variant="danger"
                size="sm"
                isLoading={deleting}
                onClick={() => void handleConfirmDelete()}
              >
                Confirm delete
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
