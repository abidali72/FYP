import { Trash2 } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Button, ErrorAlert } from "../../components/ui";
import { useAnalysisSession } from "../../hooks";
import { analyzeVideo } from "../../services";
import type { AnalysisResponse } from "../../types";
import {
  MAX_SOURCE_CONTEXT_CHARS,
  MAX_TEXT_CHARS,
  formatBytes,
  isRequestCanceled,
  normalizeApiError,
  validateVideoFile,
  type NormalizedApiError,
} from "../../utils";
import { AnalysisComposer } from "../analysis/AnalysisComposer";
import { MediaInput } from "../analysis/MediaInput";
import { InlineAnalysisReport } from "../analysis/InlineAnalysisReport";

function resolveVideoErrorTitle(err: NormalizedApiError): string {
  if (err.isTimeout) {
    return "Analysis timed out";
  }
  if (err.isNetworkError) {
    return "Cannot reach backend";
  }
  if (err.isValidationError) {
    return "Validation error";
  }
  return "Video analysis failed";
}

export function VideoAnalysisFeature() {
  const { recordAnalysis } = useAnalysisSession();
  const abortRef = useRef<AbortController | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [durationSeconds, setDurationSeconds] = useState<number | null>(null);
  const [resolution, setResolution] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const [captionText, setCaptionText] = useState("");
  const [sourceContext, setSourceContext] = useState("");
  const [skipCache, setSkipCache] = useState(false);

  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<NormalizedApiError | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const applySelectedFile = (candidate: File | null) => {
    setApiError(null);
    setResult(null);
    setUploadProgress(0);
    setDurationSeconds(null);
    setResolution(null);

    if (!candidate) {
      setFile(null);
      setPreviewUrl(null);
      return;
    }

    const err = validateVideoFile(candidate, null, captionText, sourceContext);
    if (err) {
      setValidationError(err);
      setFile(null);
      setPreviewUrl(null);
      return;
    }

    setValidationError(null);
    setFile(candidate);
    setPreviewUrl(URL.createObjectURL(candidate));
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (submitting) return;
    const err = validateVideoFile(
      file,
      durationSeconds,
      captionText,
      sourceContext,
    );
    if (err || !file) {
      setValidationError(err ?? "Select a video file.");
      return;
    }

    setValidationError(null);
    setApiError(null);
    setResult(null);
    setUploadProgress(0);
    setSubmitting(true);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const response = await analyzeVideo(
        {
          file,
          text: captionText.trim() || undefined,
          source_context: sourceContext.trim() || undefined,
          skip_cache: skipCache,
          onUploadProgress: (pct) => {
            if (!controller.signal.aborted) setUploadProgress(pct);
          },
        },
        controller.signal,
      );
      if (!controller.signal.aborted) {
        setUploadProgress(100);
        recordAnalysis(response);
        setResult(response);
        setSubmitting(false);
      }
    } catch (errValue: unknown) {
      if (!isRequestCanceled(errValue) && !controller.signal.aborted) {
        setApiError(normalizeApiError(errValue));
        setSubmitting(false);
      }
    }
  };

  const handleRemove = () => {
    applySelectedFile(null);
    setValidationError(null);
  };

  return (
    <div className="space-y-6">
      <AnalysisComposer
        mode="video"
        onSubmit={(event) => void handleSubmit(event)}
        submitting={submitting}
        upload={uploadProgress}
        onCancel={() => {
          abortRef.current?.abort();
          setSubmitting(false);
        }}
        disabled={!file || Boolean(validationError)}
        options={
          <div className="grid gap-4 sm:grid-cols-2 items-center">
            <div className="space-y-1.5">
              <label
                htmlFor="video-source-context"
                className="block text-xs font-medium text-ink-secondary"
              >
                Source context (optional)
              </label>
              <input
                id="video-source-context"
                type="text"
                maxLength={MAX_SOURCE_CONTEXT_CHARS}
                value={sourceContext}
                onChange={(e) => {
                  const nextContext = e.target.value;
                  setSourceContext(nextContext);
                  setResult(null);
                  setApiError(null);
                  if (validationError) {
                    setValidationError(
                      file
                        ? validateVideoFile(
                            file,
                            durationSeconds,
                            captionText,
                            nextContext,
                          )
                        : null,
                    );
                  }
                }}
                disabled={submitting}
                placeholder="Channel or upload context"
                className="h-9 w-full rounded-md border border-border-subtle bg-canvas px-3 text-sm text-ink placeholder:text-ink-muted focus:border-accent focus:outline-none"
              />
            </div>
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
        }
      >
        <MediaInput
          mode="video"
          selected={!!file}
          submitting={submitting}
          onSelect={applySelectedFile}
        />
        {file && previewUrl && (
          <div className="grid gap-4 rounded-lg border border-border-subtle bg-canvas/50 p-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
            <video
              src={previewUrl}
              controls
              preload="metadata"
              aria-label={`Video preview of ${file.name}`}
              onLoadedMetadata={(e) => {
                const video = e.currentTarget;
                const dur = Number.isFinite(video.duration)
                  ? video.duration
                  : null;
                setDurationSeconds(dur);
                if (video.videoWidth > 0 && video.videoHeight > 0) {
                  setResolution({
                    width: video.videoWidth,
                    height: video.videoHeight,
                  });
                }
                const metaErr = validateVideoFile(
                  file,
                  dur,
                  captionText,
                  sourceContext,
                );
                if (metaErr) {
                  setValidationError(metaErr);
                }
              }}
              className="max-h-64 w-full rounded-md bg-ink dark:bg-canvas"
            />

            <div className="flex min-w-0 flex-col justify-between space-y-3 text-xs">
              <div className="space-y-2">
                <p className="text-sm font-semibold text-ink">
                  File information
                </p>
                <dl className="grid grid-cols-2 gap-2">
                  <div>
                    <dt className="text-ink-muted">File name</dt>
                    <dd className="truncate font-medium text-ink">
                      {file.name}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-ink-muted">Format</dt>
                    <dd className="font-mono font-medium text-ink">
                      {file.type}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-ink-muted">File size</dt>
                    <dd className="tabular-nums font-mono font-medium text-ink">
                      {formatBytes(file.size)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-ink-muted">Duration</dt>
                    <dd className="tabular-nums font-mono font-medium text-ink">
                      {durationSeconds !== null
                        ? `${durationSeconds.toFixed(1)}s`
                        : "—"}
                    </dd>
                  </div>
                  {resolution && (
                    <div>
                      <dt className="text-ink-muted">Resolution</dt>
                      <dd className="tabular-nums font-mono font-medium text-ink">
                        {resolution.width} × {resolution.height}
                      </dd>
                    </div>
                  )}
                  <div>
                    <dt className="text-ink-muted">Sampling</dt>
                    <dd className="font-medium text-ink">1 fps (max 30)</dd>
                  </div>
                </dl>
              </div>

              <div>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={handleRemove}
                  disabled={submitting}
                  leftIcon={
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  }
                >
                  Remove video
                </Button>
              </div>
            </div>
          </div>
        )}

        <div className="analysis-fields ">
          {" "}
          <div className="space-y-1.5">
            <label
              htmlFor="video-caption-text"
              className="block text-xs font-medium text-ink-secondary"
            >
              Accompanying text (optional)
            </label>
            <input
              id="video-caption-text"
              type="text"
              maxLength={MAX_TEXT_CHARS}
              value={captionText}
              onChange={(e) => {
                const nextCaption = e.target.value;
                setCaptionText(nextCaption);
                setResult(null);
                setApiError(null);
                if (validationError) {
                  setValidationError(
                    file
                      ? validateVideoFile(
                          file,
                          durationSeconds,
                          nextCaption,
                          sourceContext,
                        )
                      : null,
                  );
                }
              }}
              disabled={submitting}
              placeholder="Headline, caption or claim"
              className="h-9 w-full rounded-md border border-border-subtle bg-canvas px-3 text-sm text-ink placeholder:text-ink-muted focus:border-accent focus:outline-none"
            />
          </div>
        </div>
        {validationError && (
          <ErrorAlert title="Invalid video" message={validationError} />
        )}

        {apiError && (
          <ErrorAlert
            title={resolveVideoErrorTitle(apiError)}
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

        {file && !submitting && !result && !validationError && !apiError && (
          <span role="status" className="analysis-detected">
            Ready to analyze
          </span>
        )}
      </AnalysisComposer>

      {!submitting && result && <InlineAnalysisReport response={result} />}
    </div>
  );
}
