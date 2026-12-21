import { Globe, Link2, Clipboard } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ErrorAlert } from "../../components/ui";
import { useAnalysisSession } from "../../hooks";
import { analyzeUrl } from "../../services";
import type { AnalysisResponse } from "../../types";
import {
  MAX_SOURCE_CONTEXT_CHARS,
  MAX_URL_CHARS,
  isRequestCanceled,
  normalizeApiError,
  validateUrlSubmission,
  type NormalizedApiError,
} from "../../utils";
import { AnalysisComposer } from "../analysis/AnalysisComposer";
import { InlineAnalysisReport } from "../analysis/InlineAnalysisReport";

function resolveErrorAlertTitle(
  err: NormalizedApiError,
  fallbackTitle: string,
): string {
  if (err.isTimeout) {
    return "URL analysis timed out";
  }
  if (err.isNetworkError) {
    return "Cannot reach backend";
  }
  if (err.isValidationError) {
    return "Validation error";
  }
  return fallbackTitle;
}

export function UrlAnalysisFeature({
  url,
  onChange,
}: {
  url: string;
  onChange: (value: string) => void;
}) {
  const { recordAnalysis } = useAnalysisSession();
  const field = useRef<HTMLInputElement>(null);
  const [pasteHint, setPasteHint] = useState("");
  function updateUrl(value: string) {
    onChange(value);
    setShowValidation(false);
    setApiError(null);
    setPasteHint("");
    setResult(null);
  }
  async function pasteUrl() {
    try {
      const pasted = (await navigator.clipboard.readText()).trim();
      if (!field.current || field.current.value || field.current.disabled)
        return;
      if (pasted)
        updateUrl(/^www\./i.test(pasted) ? "https://" + pasted : pasted);
      else setPasteHint("Copy a webpage address first.");
    } catch {
      setPasteHint("Paste the link directly into the URL field.");
    }
    field.current?.focus();
  }
  const [sourceContext, setSourceContext] = useState("");
  const [skipCache, setSkipCache] = useState(false);
  const [showValidation, setShowValidation] = useState(false);
  const validation = validateUrlSubmission(url, sourceContext);
  const validationError = showValidation ? validation : null;
  const [apiError, setApiError] = useState<NormalizedApiError | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (submitting) return;
    if (validation) {
      setShowValidation(true);
      return;
    }

    setShowValidation(false);
    setApiError(null);
    setResult(null);
    setSubmitting(true);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const response = await analyzeUrl(
        {
          url: url.trim(),
          source_context: sourceContext.trim() || null,
          skip_cache: skipCache,
        },
        controller.signal,
      );
      if (!controller.signal.aborted) {
        recordAnalysis(response);
        setResult(response);
        setSubmitting(false);
      }
    } catch (err: unknown) {
      if (!isRequestCanceled(err) && !controller.signal.aborted) {
        setApiError(normalizeApiError(err));
        setSubmitting(false);
      }
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
    setSubmitting(false);
  };

  const handleClear = () => {
    updateUrl("");
    setSourceContext("");
    field.current?.focus();
  };

  const host = validation ? "" : new URL(url.trim()).hostname;
  return (
    <div className="space-y-6">
      <AnalysisComposer
        mode="URL"
        onSubmit={(event) => void handleSubmit(event)}
        submitting={submitting}
        onCancel={handleCancel}
        onClear={
          url || sourceContext || validationError ? handleClear : undefined
        }
        progressLabel="Fetching and analyzing URL"
        options={
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <label
                htmlFor="url-source-context"
                className="block text-xs font-medium text-ink-secondary"
              >
                Source context (optional)
              </label>
              <input
                id="url-source-context"
                type="text"
                maxLength={MAX_SOURCE_CONTEXT_CHARS}
                value={sourceContext}
                onChange={(e) => {
                  setSourceContext(e.target.value);
                  setShowValidation(false);
                  setApiError(null);
                  setResult(null);
                }}
                disabled={submitting}
                placeholder="Shared via social feed, wire outlet, or note"
                className="h-9 w-full rounded-md border border-border-subtle bg-canvas px-3 text-sm text-ink placeholder:text-ink-muted focus:border-accent focus:outline-none"
              />
            </div>

            <div className="flex items-end pb-1.5">
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-ink-secondary">
                <input
                  type="checkbox"
                  checked={skipCache}
                  onChange={(e) => setSkipCache(e.target.checked)}
                  disabled={submitting}
                  className="h-4 w-4 rounded border-border-subtle accent-accent"
                />
                Re-fetch even if analyzed before
              </label>
            </div>
          </div>
        }
      >
        <div className="analysis-toolbar">
          <label htmlFor="url-analysis-input">Article or webpage URL</label>
          {!url && (
            <button type="button" onClick={() => void pasteUrl()}>
              <Clipboard size={15} aria-hidden="true" /> Paste
            </button>
          )}
        </div>
        <div className="analysis-url">
          <Link2 size={19} aria-hidden="true" />
          <input
            id="url-analysis-input"
            ref={field}
            type="url"
            inputMode="url"
            autoComplete="url"
            spellCheck={false}
            aria-describedby="analysis-url-info"
            maxLength={MAX_URL_CHARS}
            value={url}
            onChange={(e) => updateUrl(e.target.value)}
            disabled={submitting}
            placeholder="https://example.com/news/article"
          />
        </div>
        <p id="analysis-url-info" className="analysis-hint">
          Public HTTP or HTTPS pages up to 2 MB.
        </p>
        {pasteHint && (
          <p className="analysis-hint" role="status">
            {pasteHint}
          </p>
        )}
        {host && (
          <div className="analysis-domain" role="status">
            <Globe size={19} aria-hidden="true" />
            <span>Website to check</span>
            <strong dir="ltr">{host}</strong>
          </div>
        )}
        {validationError && (
          <ErrorAlert title="Check input" message={validationError} />
        )}

        {apiError && (
          <ErrorAlert
            title={resolveErrorAlertTitle(apiError, "URL analysis failed")}
            error={apiError}
            onRetry={
              apiError.retryable
                ? () =>
                    void handleSubmit({
                      preventDefault: () => {},
                    } as FormEvent)
                : undefined
            }
          />
        )}
      </AnalysisComposer>

      {!submitting && result && <InlineAnalysisReport response={result} />}
    </div>
  );
}
