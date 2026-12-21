import {
  ArrowRight,
  ChevronDown,
  ShieldCheck,
  SlidersHorizontal,
  X,
  ScanText,
  BookOpenCheck,
  FileSearch,
  Image as ImageIcon,
  Film,
  MapPin,
  Globe2,
  MessagesSquare,
  type LucideIcon,
} from "lucide-react";
import {
  useEffect,
  useId,
  useRef,
  useState,
  type FormEventHandler,
  type ReactNode,
} from "react";
import { Button, ProgressBar } from "../../components/ui";
import typewriter from "../../assets/analysis-typewriter.webp";

type Mode = "text" | "URL" | "image" | "video";
type Check = Mode | "claim" | "question" | "article";

const sources = [
  BookOpenCheck,
  "Source comparison",
  "Find reporting and fact-checks that support or challenge a claim.",
] as const;
const wording = [
  FileSearch,
  "Language signals",
  "Look for loaded wording and misleading phrasing.",
] as const;
const checks: Record<
  Check,
  readonly (readonly [LucideIcon, string, string])[]
> = {
  text: [
    [
      ScanText,
      "Claim detection",
      "Identify statements to check in a headline or article.",
    ],
    sources,
    wording,
  ],
  article: [
    [
      ScanText,
      "Key claims",
      "Pick out individual statements for verification.",
    ],
    sources,
    wording,
  ],
  claim: [
    sources,
    [
      MessagesSquare,
      "Evidence verdict",
      "See what the sources support, dispute or leave open.",
    ],
  ],
  question: [
    [
      BookOpenCheck,
      "Reference search",
      "Look for passages that address your question.",
    ],
    [
      MessagesSquare,
      "Cited answer",
      "See the answer and its source when evidence is available.",
    ],
  ],
  URL: [
    [
      Globe2,
      "Article extraction",
      "Read the public page and identify its main claims.",
    ],
    sources,
    [
      ImageIcon,
      "Page images",
      "Inspect available images for signs of editing.",
    ],
  ],
  image: [
    [
      ImageIcon,
      "Image integrity",
      "Look for editing and synthetic image signals.",
    ],
    [
      ScanText,
      "Text in the image",
      "Read visible text and check claims alongside your caption.",
    ],
    [
      MapPin,
      "Location clues",
      "Compare place names with available photo metadata.",
    ],
  ],
  video: [
    [
      Film,
      "Frame analysis",
      "Inspect sampled frames for manipulation and deepfake signals.",
    ],
    [ScanText, "On-screen text", "Read visible text in sampled frames."],
    sources,
  ],
};

function AnalysisGuide({ check }: { check: Check }) {
  return (
    <aside className="analysis-guide" aria-label="Analysis guide">
      <div className="guide-art">
        <img src={typewriter} width="900" height="450" alt="" />
      </div>
      <div className="guide-content">
        <h2>What we check</h2>
        <ul>
          {checks[check].map(([Icon, title, copy]) => (
            <li key={title}>
              <Icon size={19} aria-hidden="true" />
              <div>
                <strong>{title}</strong>
                <p>{copy}</p>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </aside>
  );
}

function AnalysisProgress({
  label,
  upload,
}: {
  label: string;
  upload?: number;
}) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const timer = window.setInterval(
      () => setSeconds(Math.floor((Date.now() - start) / 1000)),
      1000,
    );
    return () => window.clearInterval(timer);
  }, []);
  const uploading = upload != null && upload < 100;
  return (
    <div className="analysis-progress">
      <span role="status" className="sr-only">
        {uploading ? "Uploading file" : label}
      </span>
      <ProgressBar
        label={uploading ? "Uploading file" : label}
        value={upload ?? 0}
        indeterminate={!uploading}
        detail={uploading ? `${upload}%` : `${seconds}s elapsed`}
      />
    </div>
  );
}

interface ComposerProps {
  mode: Mode;
  check?: Check;
  children: ReactNode;
  options: ReactNode;
  onSubmit: FormEventHandler<HTMLFormElement>;
  onCancel: () => void;
  submitting: boolean;
  upload?: number;
  disabled?: boolean;
  onClear?: () => void;
  progressLabel?: string;
}

export function AnalysisComposer({
  mode,
  check = mode,
  children,
  options,
  onSubmit,
  onCancel,
  submitting,
  upload,
  disabled,
  onClear,
  progressLabel,
}: ComposerProps) {
  const optionsId = useId();
  const [expanded, setExpanded] = useState(false);
  const settings = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (expanded)
      settings.current?.querySelector<HTMLElement>("input, select")?.focus();
  }, [expanded]);

  return (
    <div className="analysis-composer">
      <form className="analysis-form" onSubmit={onSubmit} noValidate>
        {children}
        <div
          className="analysis-settings"
          id={optionsId}
          ref={settings}
          hidden={!expanded}
        >
          {options}
        </div>
        {submitting && (
          <AnalysisProgress
            label={progressLabel ?? `Analyzing ${mode}`}
            upload={upload}
          />
        )}
        <div className="analysis-actions">
          <button
            type="button"
            className="options-toggle"
            aria-controls={optionsId}
            aria-expanded={expanded}
            disabled={submitting}
            onClick={() => setExpanded(!expanded)}
          >
            <SlidersHorizontal size={17} aria-hidden="true" />
            Options
            <ChevronDown size={15} aria-hidden="true" />
          </button>
          {submitting ? (
            <Button
              type="button"
              variant="outline"
              onClick={onCancel}
              leftIcon={<X size={16} aria-hidden="true" />}
            >
              Cancel
            </Button>
          ) : (
            onClear && (
              <Button type="button" variant="ghost" onClick={onClear}>
                Clear
              </Button>
            )
          )}
          <Button
            type="submit"
            isLoading={submitting}
            disabled={disabled}
            title={
              mode === "text"
                ? "Analyze text (Ctrl or Command + Enter)"
                : undefined
            }
            rightIcon={<ArrowRight size={18} aria-hidden="true" />}
          >
            {submitting ? "Working…" : `Analyze ${mode}`}
          </Button>
        </div>
      </form>
      <AnalysisGuide check={check} />
      <details className="analysis-privacy">
        <summary>
          <ShieldCheck size={16} aria-hidden="true" /> Use public material only.{" "}
          <span>
            How data is used <ChevronDown size={14} />
          </span>
        </summary>
        <p>
          Reports can store submitted text, extracted text and location data.
          Live lookups may send excerpts and place names to external providers.
          URL checks contact the publisher. You can delete reports from History.
        </p>
      </details>
    </div>
  );
}
