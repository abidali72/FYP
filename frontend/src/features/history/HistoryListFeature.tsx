import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  LayoutGrid,
  List,
  RefreshCw,
  RotateCcw,
  Search,
  SearchX,
  SlidersHorizontal,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import clock from "../../assets/history-clock.webp";
import { ErrorAlert, ErrorState, LoadingState } from "../../components/ui";
import { HistoryRecord } from "./HistoryRecord";
import { useAnalysisSession } from "../../hooks";
import { deleteAnalysis, listAnalyses } from "../../services";
import type {
  AnalysisHistory,
  AnalysisHistoryItem,
  AnalysisStatus,
  InputType,
  RiskTier,
} from "../../types";
import {
  formatTimestamp,
  isRequestCanceled,
  normalizeApiError,
  type NormalizedApiError,
} from "../../utils";

function buildPageWindow(currentPage: number, totalPages: number): number[] {
  if (totalPages <= 5) {
    return Array.from({ length: totalPages }, (_, idx) => idx + 1);
  }
  let start = Math.max(1, currentPage - 2);
  const end = Math.min(totalPages, start + 4);
  if (end - start < 4) {
    start = Math.max(1, end - 4);
  }
  return Array.from({ length: end - start + 1 }, (_, idx) => start + idx);
}

export function HistoryListFeature() {
  const { removeCachedAnalysis } = useAnalysisSession();
  const [history, setHistory] = useState<AnalysisHistory | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const [deleteError, setDeleteError] = useState<NormalizedApiError | null>(
    null,
  );
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [pendingDeleteItem, setPendingDeleteItem] =
    useState<AnalysisHistoryItem | null>(null);

  const [grid, setGrid] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const panel = useRef<HTMLElement>(null);
  const [draft, setDraft] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(12);
  const [inputType, setInputType] = useState<InputType | "">("");
  const [statusFilter, setStatusFilter] = useState<AnalysisStatus | "">("");
  const [riskTier, setRiskTier] = useState<RiskTier | "">("");
  const [search, setSearch] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (draft.trim() === search) return;
    const timer = window.setTimeout(() => {
      setPage(1);
      setSearch(draft.trim());
    }, 250);
    return () => window.clearTimeout(timer);
  }, [draft, search]);

  function changePage(next: number) {
    setPage(next);
    if (panel.current && panel.current.getBoundingClientRect().top < 0) {
      panel.current.scrollIntoView?.({ block: "start" });
    }
  }
  const loadHistory = useCallback(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);

    void (async () => {
      try {
        const result = await listAnalyses(
          {
            page,
            page_size: pageSize,
            input_type: inputType || undefined,
            status: statusFilter || undefined,
            risk_tier: riskTier || undefined,
            search: search.trim() || undefined,
          },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          if (
            result.items.length === 0 &&
            page > Math.max(1, result.total_pages)
          ) {
            setPage(Math.max(1, result.total_pages));
            return;
          }
          setHistory(result);
          setLoading(false);
        }
      } catch (err: unknown) {
        if (!isRequestCanceled(err) && !controller.signal.aborted) {
          setError(normalizeApiError(err));
          setLoading(false);
        }
      }
    })();
  }, [inputType, page, pageSize, riskTier, search, statusFilter]);

  useEffect(() => {
    loadHistory();
    return () => {
      abortRef.current?.abort();
    };
  }, [loadHistory]);

  useEffect(() => {
    const modal = dialog.current;
    if (!pendingDeleteItem || !modal) return;
    if (modal.showModal) modal.showModal();
    else modal.open = true;
    return () => modal.close?.();
  }, [pendingDeleteItem]);

  const handleConfirmDelete = async () => {
    if (!pendingDeleteItem) {
      return;
    }
    const analysisId = pendingDeleteItem.analysis_id;
    setDeletingId(analysisId);
    setDeleteError(null);
    try {
      await deleteAnalysis(analysisId);
      removeCachedAnalysis(analysisId);
      setPendingDeleteItem(null);
      loadHistory();
    } catch (err: unknown) {
      if (!isRequestCanceled(err)) {
        setDeleteError(normalizeApiError(err));
        setPendingDeleteItem(null);
      }
    } finally {
      setDeletingId(null);
    }
  };

  const hasActiveFilters =
    Boolean(inputType) ||
    Boolean(statusFilter) ||
    Boolean(riskTier) ||
    search.trim().length > 0;

  const handleResetFilters = () => {
    setPage(1);
    setInputType("");
    setStatusFilter("");
    setRiskTier("");
    setSearch("");
    setDraft("");
  };

  const pageWindow = useMemo(
    () => (history ? buildPageWindow(history.page, history.total_pages) : []),
    [history],
  );

  const rangeStart =
    history && history.total > 0
      ? (history.page - 1) * history.page_size + 1
      : 0;
  const rangeEnd =
    history && history.total > 0 ? rangeStart + history.items.length - 1 : 0;

  const filterCount = [inputType, statusFilter, riskTier].filter(
    Boolean,
  ).length;
  const hasRecords = !!history?.items.length && !error;
  return (
    <div className="hp">
      <div className="aw-intro">
        <div>
          <p className="aw-kicker">Report archive</p>
          <h1>
            Analysis <em>history.</em>
          </h1>
          <p className="aw-lede">
            Find past analyses, compare scores and reopen reports to review the
            evidence.
          </p>
          <div className="hp-actions">
            <Link to="/analyze">
              New analysis
              <ArrowRight size={18} />
            </Link>
            <button
              onClick={loadHistory}
              disabled={loading}
              aria-label="Refresh"
            >
              <RefreshCw size={16} className={loading ? "animate-spin" : ""} />
              {loading ? "Refreshing" : "Refresh"}
            </button>
          </div>
        </div>
        <img src={clock} width="900" height="502" alt="" />
      </div>
      <section
        aria-labelledby="history-ledger-heading"
        ref={panel}
        className="hp-panel"
      >
        <header>
          <h2 id="history-ledger-heading">Saved analyses</h2>
          {history && !error && (
            <span className="hp-count" aria-live="polite">
              {history.total}
            </span>
          )}
          {hasRecords && (
            <div role="group" className="hp-view" aria-label="History layout">
              <button
                aria-pressed={!grid}
                onClick={() => setGrid(false)}
                aria-label="List view"
                title="List view"
              >
                <List size={18} />
              </button>
              <button
                aria-pressed={grid}
                onClick={() => setGrid(true)}
                aria-label="Grid view"
                title="Grid view"
              >
                <LayoutGrid size={17} />
              </button>
            </div>
          )}
        </header>
        <div className="hp-toolbar">
          <label className="hp-search">
            <Search size={18} />
            <input
              placeholder="Search"
              aria-label="Search analyses"
              type="search"
              maxLength={200}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
          </label>
          <button
            className="hp-toggle"
            onClick={() => setFiltersOpen(!filtersOpen)}
            aria-expanded={filtersOpen}
            aria-controls="history-filters"
          >
            <SlidersHorizontal size={16} /> Filters
            {filterCount > 0 && " (" + filterCount + ")"}
          </button>
          <div
            id="history-filters"
            className={filtersOpen ? "hp-filters hp-open" : "hp-filters"}
          >
            <label className="hp-select">
              <select
                aria-label="Filter by input type"
                value={inputType}
                onChange={(e) => {
                  setPage(1);
                  setInputType(e.target.value as InputType | "");
                }}
              >
                <option value="">All types</option>
                <option value="text">Text</option>
                <option value="url">URL</option>
                <option value="image">Image</option>
                <option value="meme">Meme</option>
                <option value="screenshot">Screenshot</option>
                <option value="video">Video</option>
              </select>
              <ChevronDown size={15} />
            </label>

            <label className="hp-select">
              <select
                aria-label="Filter by status"
                value={statusFilter}
                onChange={(e) => {
                  setPage(1);
                  setStatusFilter(e.target.value as AnalysisStatus | "");
                }}
              >
                <option value="">All statuses</option>
                <option value="completed">Completed</option>
                <option value="partial">Partial</option>
                <option value="processing">Processing</option>
                <option value="queued">Queued</option>
                <option value="failed">Failed</option>
              </select>
              <ChevronDown size={15} />
            </label>

            <label className="hp-select">
              <select
                aria-label="Filter by risk level"
                value={riskTier}
                onChange={(e) => {
                  setPage(1);
                  setRiskTier(e.target.value as RiskTier | "");
                }}
              >
                <option value="">All risk levels</option>
                <option value="low">Low</option>
                <option value="moderate">Moderate</option>
                <option value="high">High</option>
                <option value="inconclusive">Inconclusive</option>
              </select>
              <ChevronDown size={15} />
            </label>
          </div>
        </div>
        {hasActiveFilters && (
          <div className="hp-reset">
            <span>
              {loading
                ? "Searching…"
                : error
                  ? "Filters applied"
                  : history?.total === 1
                    ? "1 matching analysis"
                    : (history?.total ?? 0) + " matching analyses"}
            </span>
            <button onClick={handleResetFilters}>
              <RotateCcw size={14} />
              Clear filters
            </button>
          </div>
        )}
        {deleteError && (
          <ErrorAlert title="Couldn't delete analysis" error={deleteError} />
        )}
        <div className="hp-body" aria-busy={loading}>
          {error ? (
            <ErrorState
              title="Couldn't load history"
              error={error}
              onRetry={loadHistory}
            />
          ) : !history ? (
            <LoadingState title="Loading history" />
          ) : history.items.length === 0 ? (
            <div className="hp-empty">
              <span>
                {hasActiveFilters ? (
                  <SearchX size={30} />
                ) : (
                  <FolderOpen size={32} />
                )}
              </span>
              <h2>
                {hasActiveFilters ? "No matching analyses" : "No analyses yet"}
              </h2>
              <p>
                {hasActiveFilters
                  ? "Try another search or clear your filters."
                  : "Your reports will appear here after you analyze a claim, webpage, image or video."}
              </p>
              {!hasActiveFilters && (
                <Link to="/results">
                  Explore a sample report <ArrowRight size={16} />
                </Link>
              )}
            </div>
          ) : (
            <>
              <ul
                className={grid ? "hp-entries hp-grid" : "hp-entries hp-list"}
                aria-label="Analysis records"
              >
                {history.items.map((item) => (
                  <HistoryRecord
                    key={item.analysis_id}
                    item={item}
                    disabled={loading || deletingId !== null}
                    onDelete={() => setPendingDeleteItem(item)}
                  />
                ))}
              </ul>
              <footer>
                <span>
                  Showing {rangeStart}–{rangeEnd} of {history.total}
                </span>
                <label className="hp-select">
                  <select
                    aria-label="Items per page"
                    value={String(pageSize)}
                    onChange={(e) => {
                      setPage(1);
                      setPageSize(Number(e.target.value));
                    }}
                  >
                    <option value="12">12 / page</option>
                    <option value="24">24 / page</option>
                    <option value="48">48 / page</option>
                  </select>
                  <ChevronDown size={15} />
                </label>

                {history.total_pages > 1 && (
                  <nav aria-label="History pages">
                    <span className="sr-only">
                      Page {history.page} of {history.total_pages}
                    </span>
                    <button
                      aria-label="Previous"
                      disabled={loading || history.page <= 1}
                      onClick={() => changePage(history.page - 1)}
                    >
                      <ChevronLeft size={18} />
                    </button>
                    {pageWindow.map((n) => (
                      <button
                        key={n}
                        disabled={loading}
                        aria-label={"Page " + n}
                        aria-current={history.page === n ? "page" : undefined}
                        onClick={() => changePage(n)}
                      >
                        {n}
                      </button>
                    ))}
                    <button
                      aria-label="Next"
                      disabled={loading || !history.has_next}
                      onClick={() => changePage(history.page + 1)}
                    >
                      <ChevronRight size={18} />
                    </button>
                  </nav>
                )}
              </footer>
            </>
          )}
        </div>
      </section>
      {pendingDeleteItem && (
        <dialog
          ref={dialog}
          role="alertdialog"
          aria-labelledby="confirm-delete-dialog-title"
          aria-describedby="confirm-delete-dialog-desc"
          onCancel={(event) => {
            event.preventDefault();
            if (!deletingId) setPendingDeleteItem(null);
          }}
        >
          <AlertTriangle size={24} />
          <h2 id="confirm-delete-dialog-title">Delete analysis record?</h2>
          <p id="confirm-delete-dialog-desc">
            This permanently deletes the report and extracted locations for{" "}
            <strong>
              {pendingDeleteItem.title_or_snippet ||
                pendingDeleteItem.analysis_id}
            </strong>{" "}
            ({pendingDeleteItem.input_type} ·{" "}
            {formatTimestamp(pendingDeleteItem.created_at)}).
          </p>
          <div>
            <button
              disabled={!!deletingId}
              onClick={() => setPendingDeleteItem(null)}
            >
              Cancel
            </button>
            <button
              disabled={!!deletingId}
              onClick={() => void handleConfirmDelete()}
            >
              {deletingId ? "Deleting…" : "Confirm delete"}
            </button>
          </div>
        </dialog>
      )}
    </div>
  );
}
