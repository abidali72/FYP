import {
  ArrowDown,
  ArrowRight,
  Clipboard,
  ChevronDown,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Button, ErrorAlert, LoadingState } from "../../components/ui";
import { useAnalysisSession } from "../../hooks";
import { analyzeText, verifyFact } from "../../services";
import type { AnalysisResponse, FactVerifyResponse } from "../../types";
import {
  MAX_CLAIM_CHARS,
  MAX_CLAIM_CONTEXT_CHARS,
  MAX_SOURCE_CONTEXT_CHARS,
  MAX_TEXT_CHARS,
  MIN_CLAIM_CHARS,
  MIN_CLAIM_WORDS,
  countAlphabeticTokens,
  isQuestionText,
  isRequestCanceled,
  needsClaimVerification,
  normalizeApiError,
  validateTextSubmission,
  type NormalizedApiError,
} from "../../utils";
import { AnalysisComposer } from "../analysis/AnalysisComposer";
import { InlineAnalysisReport } from "../analysis/InlineAnalysisReport";
import { ClaimVerificationReport } from "./ClaimVerificationReport";

type TextResult =
  | { kind: "analysis"; response: AnalysisResponse }
  | { kind: "claim"; response: FactVerifyResponse };

function resolveErrorAlertTitle(
  err: NormalizedApiError,
  fallbackTitle: string,
): string {
  if (err.isTimeout) {
    return "Analysis timed out";
  }
  if (err.isNetworkError) {
    return "Cannot reach backend";
  }
  if (err.isValidationError) {
    return "Validation error";
  }
  return fallbackTitle;
}

export function TextAnalysisFeature() {
  const { recordAnalysis } = useAnalysisSession();
  const [text, setText] = useState("");
  const [sourceContext, setSourceContext] = useState("");
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const contextRef = useRef<HTMLInputElement>(null);
  const reportRef = useRef<HTMLDivElement>(null);
  const [pasteHint, setPasteHint] = useState("");
  const [showOptions, setShowOptions] = useState(false);
  const [skipCache, setSkipCache] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<NormalizedApiError | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<TextResult | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (showOptions) contextRef.current?.focus();
  }, [showOptions]);

  useEffect(() => {
    const report = reportRef.current;
    if (result && report && !report.closest("[hidden]")) {
      report.scrollIntoView?.({ block: "start" });
    }
  }, [result, submitting]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const trimmedText = text.trim();
  const trimmedLength = trimmedText.length;
  const wordCount = countAlphabeticTokens(trimmedText);
  const isQuestion = trimmedLength > 0 && isQuestionText(trimmedText);
  const shortClaim = needsClaimVerification(
    trimmedLength,
    wordCount,
    trimmedText,
  );
  const maxLength =
    shortClaim && trimmedLength > 0 ? MAX_CLAIM_CHARS : MAX_TEXT_CHARS;
  const isOverLimit = trimmedLength > maxLength;
  const isBelowMinimum =
    text.length > 0 &&
    (trimmedLength < MIN_CLAIM_CHARS || wordCount < MIN_CLAIM_WORDS);

  function updateText(value: string) {
    setText(value);
    setValidationError(null);
    setApiError(null);
    setPasteHint("");
    setResult(null);
  }

  async function pasteText() {
    try {
      const pasted = await navigator.clipboard.readText();
      if (
        !inputRef.current ||
        inputRef.current.value ||
        inputRef.current.disabled
      )
        return;
      if (pasted.trim()) updateText(pasted);
      else
        setPasteHint(
          "Your clipboard has no text. Copy a claim or article first.",
        );
    } catch {
      setPasteHint(
        "Paste directly into the text field using your keyboard or device menu.",
      );
    }
    inputRef.current?.focus();
  }

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const validation = validateTextSubmission(text, sourceContext);
    if (validation) {
      setValidationError(validation);
      return;
    }

    setValidationError(null);
    setApiError(null);
    setResult(null);
    setSubmitting(true);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const context = sourceContext.trim() || null;
      if (shortClaim) {
        const response = await verifyFact(
          { claim: trimmedText, title: context, skip_cache: skipCache },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          if (response.analysis) {
            recordAnalysis(response.analysis);
          }
          setResult({ kind: "claim", response });
        }
      } else {
        const response = await analyzeText(
          { text: trimmedText, source_context: context, skip_cache: skipCache },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          recordAnalysis(response);
          setResult({ kind: "analysis", response });
        }
      }
      if (!controller.signal.aborted) {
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
    updateText("");
    setSourceContext("");
    inputRef.current?.focus();
  };

  return (
    <div className="space-y-6">
      <AnalysisComposer onSubmit={(event) => void handleSubmit(event)}>
        <div className="aw-editor">
          <label className="sr-only" htmlFor="text-analysis-input">
            Claim or article text
          </label>
          <textarea
            id="text-analysis-input"
            ref={inputRef}
            aria-describedby="text-counts"
            value={text}
            onChange={(e) => updateText(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" &&
                (e.ctrlKey || e.metaKey) &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                e.currentTarget.form?.requestSubmit();
              }
            }}
            rows={5}
            disabled={submitting}
            placeholder="Ask a question, or paste a claim, headline, or article here…"
          />
          {!text && (
            <button
              type="button"
              className="aw-paste"
              onClick={() => void pasteText()}
            >
              <Clipboard size={16} aria-hidden="true" /> Paste
            </button>
          )}
          {pasteHint && (
            <p role="status" className="aw-hint">
              {pasteHint}
            </p>
          )}
          <div className="aw-meta">
            {!text ? (
              <button
                type="button"
                className="aw-example"
                onClick={() => {
                  updateText("Islamabad is the capital of Pakistan.");
                  inputRef.current?.focus();
                }}
              >
                <Sparkles size={16} aria-hidden="true" />
                Try an example
              </button>
            ) : result ? (
              <button
                type="button"
                className="aw-example"
                onClick={() => reportRef.current?.focus()}
              >
                View results <ArrowDown size={16} aria-hidden="true" />
              </button>
            ) : (
              <span className="aw-hint" role="status">
                {isOverLimit
                  ? "Text exceeds the character limit"
                  : isBelowMinimum
                    ? `Minimum ${MIN_CLAIM_CHARS} characters and ${MIN_CLAIM_WORDS} words`
                    : isQuestion
                      ? "Question & evidence answer"
                      : shortClaim
                        ? "Claim verification"
                        : "Full text analysis"}
              </span>
            )}
            <div id="text-counts" className="aw-counts">
              <span>
                {wordCount} {wordCount === 1 ? "word" : "words"}
              </span>
              <span aria-hidden="true">·</span>
              <span
                className={
                  isOverLimit ? "text-amber-700 dark:text-amber-400" : ""
                }
              >
                {trimmedLength.toLocaleString()} / {maxLength.toLocaleString()}{" "}
                characters
              </span>
            </div>
          </div>
        </div>
        <div id="text-options" hidden={!showOptions} className="aw-settings">
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <label
                htmlFor="text-source-context"
                className="block text-xs font-medium text-ink-secondary"
              >
                Source context (optional)
              </label>
              <input
                id="text-source-context"
                ref={contextRef}
                type="text"
                maxLength={
                  shortClaim && trimmedLength > 0
                    ? MAX_CLAIM_CONTEXT_CHARS
                    : MAX_SOURCE_CONTEXT_CHARS
                }
                value={sourceContext}
                onChange={(e) => setSourceContext(e.target.value)}
                disabled={submitting}
                placeholder="Publication, URL, or context note"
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
                Re-run even if analyzed before
              </label>
            </div>
          </div>
        </div>

        {validationError && (
          <ErrorAlert title="Check input" message={validationError} />
        )}

        {apiError && (
          <ErrorAlert
            title={resolveErrorAlertTitle(apiError, "Text analysis failed")}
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

        <div className="aw-actions">
          <button
            type="button"
            className="aw-options"
            aria-controls="text-options"
            aria-expanded={showOptions}
            onClick={() => setShowOptions(!showOptions)}
          >
            <SlidersHorizontal size={17} aria-hidden="true" /> Options
            <ChevronDown size={15} aria-hidden="true" />
          </button>
          {submitting ? (
            <Button
              type="button"
              variant="outline"
              onClick={handleCancel}
              leftIcon={<X className="h-4 w-4" aria-hidden="true" />}
            >
              Cancel
            </Button>
          ) : (
            <Button
              type="button"
              variant="ghost"
              onClick={handleClear}
              disabled={!text && !sourceContext && !result}
            >
              Clear
            </Button>
          )}
          <Button
            type="submit"
            variant="primary"
            isLoading={submitting}
            title="Analyze text (Ctrl or Command + Enter)"
            rightIcon={<ArrowRight size={18} aria-hidden="true" />}
          >
            Analyze text
          </Button>
        </div>
      </AnalysisComposer>

      {submitting && (
        <LoadingState
          title={shortClaim ? "Checking cited evidence" : "Analyzing text"}
          description="Live source checks can take a few minutes. Keep this page open while the report is prepared."
        />
      )}

      {!submitting && result && (
        <div className="aw-report" ref={reportRef} tabIndex={-1}>
          {result.kind === "claim" ? (
            <ClaimVerificationReport result={result.response} />
          ) : (
            <InlineAnalysisReport response={result.response} />
          )}
        </div>
      )}
    </div>
  );
}
