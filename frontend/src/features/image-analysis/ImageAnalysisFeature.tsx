import { Trash2 } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Button, ErrorAlert } from "../../components/ui";
import { useAnalysisSession } from "../../hooks";
import { analyzeImage } from "../../services";
import type { AnalysisResponse, ImageInputSubtype } from "../../types";
import {
  MAX_SOURCE_CONTEXT_CHARS,
  MAX_TEXT_CHARS,
  formatBytes,
  isRequestCanceled,
  normalizeApiError,
  validateImageFile,
  type NormalizedApiError,
} from "../../utils";
import { AnalysisComposer } from "../analysis/AnalysisComposer";
import { MediaInput } from "../analysis/MediaInput";
import { InlineAnalysisReport } from "../analysis/InlineAnalysisReport";

function resolveImageErrorTitle(err: NormalizedApiError): string {
  if (err.isTimeout) {
    return "Analysis timed out";
  }
  if (err.isNetworkError) {
    return "Cannot reach backend";
  }
  if (err.isValidationError) {
    return "Validation error";
  }
  return "Image analysis failed";
}

export function ImageAnalysisFeature() {
  const { recordAnalysis } = useAnalysisSession();
  const abortRef = useRef<AbortController | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dimensions, setDimensions] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const [inputType, setInputType] = useState<ImageInputSubtype>("image");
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
    setDimensions(null);

    if (!candidate) {
      setFile(null);
      setPreviewUrl(null);
      return;
    }

    const err = validateImageFile(candidate, captionText, sourceContext);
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
    const err = validateImageFile(file, captionText, sourceContext, dimensions);
    if (err || !file) {
      setValidationError(err ?? "Select an image file.");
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
      const response = await analyzeImage(
        {
          file,
          input_type: inputType,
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
        mode="image"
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
                htmlFor="image-source-context"
                className="block text-xs font-medium text-ink-secondary"
              >
                Source context (optional)
              </label>
              <input
                id="image-source-context"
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
                        ? validateImageFile(
                            file,
                            captionText,
                            nextContext,
                            dimensions,
                          )
                        : null,
                    );
                  }
                }}
                disabled={submitting}
                placeholder="Where the image appeared"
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
          mode="image"
          selected={!!file}
          submitting={submitting}
          onSelect={applySelectedFile}
        />
        {file && previewUrl && (
          <div className="flex flex-col gap-4 rounded-lg border border-border-subtle bg-canvas/50 p-4 sm:flex-row sm:items-center">
            <img
              src={previewUrl}
              alt={`Preview of ${file.name}`}
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                  const nextDimensions = {
                    width: img.naturalWidth,
                    height: img.naturalHeight,
                  };
                  setDimensions(nextDimensions);
                  const dimErr = validateImageFile(
                    file,
                    captionText,
                    sourceContext,
                    nextDimensions,
                  );
                  if (dimErr) {
                    setValidationError(dimErr);
                  }
                }
              }}
              className="h-32 w-full rounded-md border border-border-subtle bg-elevated object-contain sm:w-44"
            />
            <div className="min-w-0 flex-1 space-y-1 text-xs">
              <p className="truncate text-sm font-medium text-ink">
                {file.name}
              </p>
              <p className="font-mono tabular-nums text-ink-muted">
                {file.type} · {formatBytes(file.size)}
                {dimensions
                  ? ` · ${dimensions.width} × ${dimensions.height} px`
                  : ""}
              </p>
              <div className="pt-2">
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
                  Remove file
                </Button>
              </div>
            </div>
          </div>
        )}

        <div className="analysis-fields image-fields">
          {" "}
          <div className="space-y-1.5">
            <label
              htmlFor="image-subtype"
              className="block text-xs font-medium text-ink-secondary"
            >
              Content type
            </label>
            <select
              id="image-subtype"
              value={inputType}
              onChange={(e) => {
                setInputType(e.target.value as ImageInputSubtype);
                setResult(null);
                setApiError(null);
              }}
              disabled={submitting}
              className="h-9 w-full rounded-md border border-border-subtle bg-canvas px-2.5 text-sm text-ink focus:border-accent focus:outline-none"
            >
              <option value="image">Photograph / image</option>
              <option value="meme">Meme</option>
              <option value="screenshot">Screenshot</option>
            </select>
          </div>
          <div className="space-y-1.5">
            <label
              htmlFor="image-caption-text"
              className="block text-xs font-medium text-ink-secondary"
            >
              Accompanying text (optional)
            </label>
            <input
              id="image-caption-text"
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
                      ? validateImageFile(
                          file,
                          nextCaption,
                          sourceContext,
                          dimensions,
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
          <ErrorAlert title="Invalid image" message={validationError} />
        )}

        {apiError && (
          <ErrorAlert
            title={resolveImageErrorTitle(apiError)}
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
