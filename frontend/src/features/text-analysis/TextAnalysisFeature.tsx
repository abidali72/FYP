import {
  ArrowDown,
  ArrowRight,
  Clipboard,
  Maximize2,
  Minimize2,
  Sparkles,
} from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ErrorAlert } from "../../components/ui";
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

const examples = [
  ["Claim", "Islamabad is the capital of Pakistan."],
  ["Question", "When did Pakistan win its first Cricket World Cup?"],
  [
    "Article",
    "A new study claims that replacing all city buses with electric vehicles would cut air pollution in half within one year. Researchers say the results depend on how the electricity is generated.",
  ],
] as const;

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

export function TextAnalysisFeature({
  initialDraft = "",
  onUseUrl,
}: {
  initialDraft?: string;
  onUseUrl?: (url: string) => void;
}) {
  const { recordAnalysis } = useAnalysisSession();
  const [text, setText] = useState(initialDraft);
  const [sourceContext, setSourceContext] = useState("");
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const reportRef = useRef<HTMLDivElement>(null);
  const [pasteHint, setPasteHint] = useState("");
  const [expanded, setExpanded] = useState(false);
  const [skipCache, setSkipCache] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<NormalizedApiError | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<TextResult | null>(null);
  const abortRef = useRef<AbortController | null>(null);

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
  const linkOnly = /^(https?:\/\/|www\.)\S+$/i.test(trimmedText);
  const check =
    !trimmedLength || linkOnly
      ? "text"
      : isQuestion
        ? "question"
        : shortClaim
          ? "claim"
          : "article";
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
    if (submitting) return;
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
    setExpanded(false);
    setSourceContext("");
    inputRef.current?.focus();
  };

  return (
    <div className="space-y-6">
      <AnalysisComposer
        mode="text"
        check={check}
        submitting={submitting}
        onSubmit={(event) => void handleSubmit(event)}
        onCancel={handleCancel}
        onClear={
          text || sourceContext || validationError ? handleClear : undefined
        }
        progressLabel={
          shortClaim ? "Checking cited evidence" : "Analyzing text"
        }
        options={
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
                type="text"
                maxLength={
                  shortClaim && trimmedLength > 0
                    ? MAX_CLAIM_CONTEXT_CHARS
                    : MAX_SOURCE_CONTEXT_CHARS
                }
                value={sourceContext}
                onChange={(e) => {
                  setSourceContext(e.target.value);
                  setResult(null);
                  setApiError(null);
                  setValidationError(null);
                }}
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
        }
      >
        <div className="analysis-toolbar">
          <label htmlFor="text-analysis-input">Claim or article text</label>
          <div>
            {!text && (
              <button type="button" onClick={() => void pasteText()}>
                <Clipboard size={15} aria-hidden="true" /> Paste
              </button>
            )}
            <button
              type="button"
              aria-label={expanded ? "Shrink editor" : "Expand editor"}
              title={expanded ? "Shrink editor" : "Expand editor"}
              aria-expanded={expanded}
              aria-controls="text-analysis-input"
              onClick={() => {
                setExpanded(!expanded);
                inputRef.current?.focus();
              }}
            >
              {expanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
            </button>
          </div>
        </div>
        <div className="analysis-editor" data-expanded={expanded}>
          <textarea
            id="text-analysis-input"
            ref={inputRef}
            dir="auto"
            aria-describedby="text-counts"
            aria-keyshortcuts="Control+Enter Meta+Enter"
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
            rows={6}
            disabled={submitting}
            placeholder="Type a claim, ask a question or paste an article…"
          />
          <div className="analysis-editor-info">
            {result ? (
              <button
                type="button"
                className="analysis-jump"
                onClick={() => {
                  reportRef.current?.focus();
                  reportRef.current?.scrollIntoView?.({ block: "start" });
                }}
              >
                View results <ArrowDown size={14} />
              </button>
            ) : !trimmedText ? (
              <span className="analysis-shortcut">
                <kbd>Ctrl</kbd> + <kbd>Enter</kbd> to analyze
              </span>
            ) : (
              <span
                role="status"
                className={
                  isBelowMinimum || isOverLimit || linkOnly
                    ? "analysis-caution"
                    : "analysis-detected"
                }
              >
                {linkOnly
                  ? "Link detected"
                  : isOverLimit
                    ? "Character limit exceeded"
                    : isBelowMinimum
                      ? `Minimum ${MIN_CLAIM_CHARS} characters and ${MIN_CLAIM_WORDS} words`
                      : isQuestion
                        ? "Question & evidence answer"
                        : shortClaim
                          ? "Claim verification"
                          : "Full text analysis"}
              </span>
            )}
            <span id="text-counts">
              {wordCount} {wordCount === 1 ? "word" : "words"} ·{" "}
              {trimmedLength.toLocaleString()} / {maxLength.toLocaleString()}{" "}
              characters
            </span>
          </div>
        </div>
        {pasteHint && (
          <p className="analysis-hint" role="status">
            {pasteHint}
          </p>
        )}
        {!text && (
          <div className="analysis-examples">
            <span>
              <Sparkles size={15} aria-hidden="true" /> Try an example
            </span>
            {examples.map(([label, value]) => (
              <button
                type="button"
                key={label}
                onClick={() => {
                  updateText(value);
                  inputRef.current?.focus();
                }}
              >
                {label}
              </button>
            ))}
          </div>
        )}
        {linkOnly && (
          <div className="analysis-link-hint">
            {onUseUrl ? (
              <button
                type="button"
                onClick={() =>
                  onUseUrl(
                    /^www\./i.test(trimmedText)
                      ? "https://" + trimmedText
                      : trimmedText,
                  )
                }
              >
                Open in URL analysis <ArrowRight size={16} />
              </button>
            ) : (
              <span>
                The URL tab already has a draft. Open it to review or replace
                that link.
              </span>
            )}
          </div>
        )}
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
      </AnalysisComposer>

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
