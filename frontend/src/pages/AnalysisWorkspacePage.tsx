import {
  FileText,
  Film,
  Image as ImageIcon,
  Link2,
  History,
  ArrowUpRight,
} from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { ImageAnalysisFeature } from "../features/image-analysis/ImageAnalysisFeature";
import { TextAnalysisFeature } from "../features/text-analysis/TextAnalysisFeature";
import { UrlAnalysisFeature } from "../features/url-analysis/UrlAnalysisFeature";
import { VideoAnalysisFeature } from "../features/video-analysis/VideoAnalysisFeature";
import "./AnalysisWorkspacePage.css";

const MODES = [
  { id: "text", label: "Text", icon: FileText },
  { id: "url", label: "URL", icon: Link2 },
  {
    id: "image",
    label: "Image",
    icon: ImageIcon,
  },
  { id: "video", label: "Video", icon: Film },
] as const;

type AnalysisMode = (typeof MODES)[number]["id"];

export function AnalysisWorkspacePage() {
  const [params, setParams] = useSearchParams();
  const draft = useLocation().state?.workspaceDraft;
  const [url, setUrl] = useState((): string =>
    draft?.mode === "url" && typeof draft.content === "string"
      ? draft.content
      : "",
  );
  const activeIndex = Math.max(
    0,
    MODES.findIndex(({ id }) => id === params.get("mode")),
  );
  const activeMode = MODES[activeIndex].id;
  const [openedModes, setOpenedModes] = useState<Set<AnalysisMode>>(
    () => new Set([activeMode]),
  );
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    setOpenedModes((current) =>
      current.has(activeMode) ? current : new Set([...current, activeMode]),
    );
  }, [activeMode]);

  function selectMode(mode: AnalysisMode) {
    if (mode !== activeMode) {
      setParams({ mode });
    }
  }

  function handleTabKey(
    event: KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) {
    const last = MODES.length - 1;
    let nextIndex: number;
    switch (event.key) {
      case "ArrowLeft":
        nextIndex = index === 0 ? last : index - 1;
        break;
      case "ArrowRight":
        nextIndex = index === last ? 0 : index + 1;
        break;
      case "Home":
        nextIndex = 0;
        break;
      case "End":
        nextIndex = last;
        break;
      default:
        return;
    }
    event.preventDefault();
    selectMode(MODES[nextIndex].id);
    tabRefs.current[nextIndex]?.focus();
  }

  return (
    <div className="analyze-page">
      <header className="analysis-heading">
        <div>
          <p className="aw-kicker">Verification workspace</p>
          <h1>
            Analyze <em>content.</em>
          </h1>
        </div>
        <Link to="/history">
          <History size={17} aria-hidden="true" /> History{" "}
          <ArrowUpRight size={15} aria-hidden="true" />
        </Link>
      </header>

      <div role="tablist" aria-label="Analysis type" className="analysis-tabs">
        {MODES.map(({ id, label, icon: Icon }, index) => {
          const selected = id === activeMode;
          return (
            <button
              key={id}
              ref={(element) => {
                tabRefs.current[index] = element;
              }}
              id={"analysis-tab-" + id}
              role="tab"
              type="button"
              aria-controls={"analysis-panel-" + id}
              aria-selected={selected}
              tabIndex={selected ? 0 : -1}
              onClick={() => selectMode(id)}
              onKeyDown={(event) => handleTabKey(event, index)}
            >
              <Icon size={19} strokeWidth={1.8} aria-hidden="true" />
              {label}
            </button>
          );
        })}
      </div>

      {MODES.map(({ id }) => (
        <section
          key={id}
          role="tabpanel"
          id={"analysis-panel-" + id}
          aria-labelledby={"analysis-tab-" + id}
          hidden={id !== activeMode}
        >
          {(id === activeMode || openedModes.has(id)) &&
            (id === "text" ? (
              <TextAnalysisFeature
                initialDraft={
                  draft?.mode === "text" && typeof draft.content === "string"
                    ? draft.content
                    : undefined
                }
                onUseUrl={
                  url.trim()
                    ? undefined
                    : (value) => {
                        setUrl(value);
                        selectMode("url");
                        tabRefs.current[1]?.focus();
                      }
                }
              />
            ) : id === "url" ? (
              <UrlAnalysisFeature url={url} onChange={setUrl} />
            ) : id === "image" ? (
              <ImageAnalysisFeature />
            ) : (
              <VideoAnalysisFeature />
            ))}
        </section>
      ))}
    </div>
  );
}
