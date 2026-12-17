import { formatBytes } from "./formatters";

export const MIN_TEXT_CHARS = 50;
export const MAX_TEXT_CHARS = 10_000;
export const MIN_NLP_ALPHA_TOKENS = 15;
export const MIN_CLAIM_CHARS = 10;
export const MIN_CLAIM_WORDS = 3;
export const MAX_CLAIM_CHARS = 5_000;
export const MAX_CLAIM_CONTEXT_CHARS = 300;
export const MAX_URL_CHARS = 2048;
export const MAX_SOURCE_CONTEXT_CHARS = 500;

export const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024;
export const MAX_VIDEO_SIZE_BYTES = 50 * 1024 * 1024;
export const MAX_VIDEO_DURATION_SECONDS = 300;
export const MIN_IMAGE_DIMENSION_PX = 16;
export const MAX_IMAGE_DIMENSION_PX = 8192;
export const MAX_IMAGE_PIXELS = 25_000_000;

export const ALLOWED_IMAGE_MIME_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
] as const;

export const ALLOWED_VIDEO_MIME_TYPES = ["video/mp4", "video/webm"] as const;

const URL_IN_TEXT_REGEX = /(?:https?:\/\/|www\.)\S+/gi;
const ALPHA_TOKEN_REGEX = /\p{L}+/gu;

export function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) {
    return 0;
  }
  return trimmed.split(/\s+/).length;
}

export function countAlphabeticTokens(text: string): number {
  const withoutUrls = text.replace(URL_IN_TEXT_REGEX, " ").trim();
  if (!withoutUrls) {
    return 0;
  }
  return withoutUrls.match(ALPHA_TOKEN_REGEX)?.length ?? 0;
}

export function validateSourceContext(sourceContext?: string): string | null {
  if (sourceContext && sourceContext.length > MAX_SOURCE_CONTEXT_CHARS) {
    return `Source context must be ${MAX_SOURCE_CONTEXT_CHARS} characters or fewer.`;
  }
  return null;
}

const QUESTION_INTERROGATIVE_REGEX =
  /^(?:(?:can|could|would)\s+you\s+(?:please\s+)?(?:confirm|tell\s+me|explain|check|verify)\s+|do\s+you\s+know\s+|please\s+(?:tell\s+me|confirm)\s+|tell\s+me\s+|is\s+it\s+(?:true|accurate|correct)\s+(?:that\s+)?)?(?:who|what|where|when|why|how|which|is|are|was|were|did|does|do|has|have|had|can|could|will|would|should)\b/i;

export function isQuestionText(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed || trimmed.length > 450 || /[\r\n]/.test(trimmed)) {
    return false;
  }
  const hasQuestionMark = trimmed.endsWith("?") || trimmed.endsWith("؟");
  if (hasQuestionMark) {
    return true;
  }
  return (
    QUESTION_INTERROGATIVE_REGEX.test(trimmed) &&
    !/[.!]\s+\S/.test(trimmed) &&
    countWords(trimmed) <= 28
  );
}

export function needsClaimVerification(
  charCount: number,
  wordCount: number,
  text?: string,
): boolean {
  return (
    charCount < MIN_TEXT_CHARS ||
    wordCount < MIN_NLP_ALPHA_TOKENS ||
    (text ? isQuestionText(text) : false)
  );
}

export function validateTextSubmission(
  text: string,
  sourceContext?: string,
): string | null {
  const trimmed = text.trim();
  if (!trimmed) {
    return "Enter text to analyze.";
  }
  const withoutUrls = trimmed.replace(URL_IN_TEXT_REGEX, " ").trim();
  const alphaTokens = countAlphabeticTokens(trimmed);
  if (!withoutUrls && alphaTokens === 0) {
    return "Link-only input is not accepted here. Paste the claim or use URL analysis.";
  }
  if (trimmed.length < MIN_CLAIM_CHARS || alphaTokens < MIN_CLAIM_WORDS) {
    return `Enter at least ${MIN_CLAIM_CHARS} characters and ${MIN_CLAIM_WORDS} alphabetic words (${trimmed.length} chars, ${alphaTokens} words entered).`;
  }
  const shortClaim = needsClaimVerification(
    trimmed.length,
    alphaTokens,
    trimmed,
  );
  const maxLength = shortClaim ? MAX_CLAIM_CHARS : MAX_TEXT_CHARS;
  if (trimmed.length > maxLength) {
    return `Text exceeds the ${maxLength.toLocaleString()} character limit.`;
  }
  if (
    shortClaim &&
    (sourceContext?.trim().length ?? 0) > MAX_CLAIM_CONTEXT_CHARS
  ) {
    return `Source context must be ${MAX_CLAIM_CONTEXT_CHARS} characters or fewer for short claims.`;
  }
  return validateSourceContext(sourceContext);
}

export function validateUrlSubmission(
  url: string,
  sourceContext?: string,
): string | null {
  const trimmed = url.trim();
  if (!trimmed) {
    return "Enter an article or webpage URL to analyze.";
  }
  if (trimmed.length > MAX_URL_CHARS) {
    return `URL exceeds the ${MAX_URL_CHARS.toLocaleString()} character limit.`;
  }
  if (/\s/.test(trimmed)) {
    return "URL must not contain spaces.";
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return "Enter a valid http:// or https:// URL.";
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return "Only http:// and https:// URLs are supported.";
  }
  if (!parsed.hostname) {
    return "Enter a valid URL with a hostname.";
  }
  return validateSourceContext(sourceContext);
}

export function validateImageFile(
  file: File | null,
  captionText?: string,
  sourceContext?: string,
  dimensions?: { width: number; height: number } | null,
): string | null {
  if (!file) {
    return "Select a JPEG, PNG, or WebP image file.";
  }
  if (file.size <= 0) {
    return "The selected file is empty.";
  }
  if (
    !ALLOWED_IMAGE_MIME_TYPES.includes(
      file.type as (typeof ALLOWED_IMAGE_MIME_TYPES)[number],
    )
  ) {
    return "Unsupported image format. Upload a JPEG, PNG, or WebP file.";
  }
  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return `Image is ${formatBytes(file.size)}. Maximum size is ${formatBytes(MAX_IMAGE_SIZE_BYTES)}.`;
  }
  if (dimensions) {
    const { width, height } = dimensions;
    if (
      width < MIN_IMAGE_DIMENSION_PX ||
      height < MIN_IMAGE_DIMENSION_PX ||
      width > MAX_IMAGE_DIMENSION_PX ||
      height > MAX_IMAGE_DIMENSION_PX
    ) {
      return `Image dimensions ${width}×${height} px must be between ${MIN_IMAGE_DIMENSION_PX} and ${MAX_IMAGE_DIMENSION_PX} px per side.`;
    }
    if (width * height > MAX_IMAGE_PIXELS) {
      return `Image pixel count (${(width * height).toLocaleString()}) exceeds the ${MAX_IMAGE_PIXELS.toLocaleString()} pixel limit.`;
    }
  }
  if (captionText && captionText.trim().length > MAX_TEXT_CHARS) {
    return `Caption text exceeds ${MAX_TEXT_CHARS.toLocaleString()} characters.`;
  }
  return validateSourceContext(sourceContext);
}

export function validateVideoFile(
  file: File | null,
  durationSeconds: number | null,
  captionText?: string,
  sourceContext?: string,
): string | null {
  if (!file) {
    return "Select an MP4 or WebM video file.";
  }
  if (file.size <= 0) {
    return "The selected file is empty.";
  }
  if (
    !ALLOWED_VIDEO_MIME_TYPES.includes(
      file.type as (typeof ALLOWED_VIDEO_MIME_TYPES)[number],
    )
  ) {
    return "Unsupported video format. Upload an MP4 or WebM file.";
  }
  if (file.size > MAX_VIDEO_SIZE_BYTES) {
    return `Video is ${formatBytes(file.size)}. Maximum size is ${formatBytes(MAX_VIDEO_SIZE_BYTES)}.`;
  }
  if (
    durationSeconds !== null &&
    Number.isFinite(durationSeconds) &&
    durationSeconds > MAX_VIDEO_DURATION_SECONDS
  ) {
    return `Video duration is ${durationSeconds.toFixed(1)}s. Maximum length is ${MAX_VIDEO_DURATION_SECONDS}s.`;
  }
  if (captionText && captionText.trim().length > MAX_TEXT_CHARS) {
    return `Caption text exceeds ${MAX_TEXT_CHARS.toLocaleString()} characters.`;
  }
  return validateSourceContext(sourceContext);
}
