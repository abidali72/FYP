import { FileText, Film, Image as ImageIcon, Link2 } from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { ImageAnalysisFeature } from "../features/image-analysis/ImageAnalysisFeature";
import { TextAnalysisFeature } from "../features/text-analysis/TextAnalysisFeature";
import { UrlAnalysisFeature } from "../features/url-analysis/UrlAnalysisFeature";
import { VideoAnalysisFeature } from "../features/video-analysis/VideoAnalysisFeature";
import typewriter from "../assets/analysis-typewriter.webp";

const MODES = [
  { id: "text", label: "Text", icon: FileText, Feature: TextAnalysisFeature },
  { id: "url", label: "URL", icon: Link2, Feature: UrlAnalysisFeature },
  {
    id: "image",
    label: "Image",
    icon: ImageIcon,
    Feature: ImageAnalysisFeature,
  },
  { id: "video", label: "Video", icon: Film, Feature: VideoAnalysisFeature },
] as const;

type AnalysisMode = (typeof MODES)[number]["id"];

export function AnalysisWorkspacePage() {
  const [params, setParams] = useSearchParams();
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
    <div>
      <div className="aw-intro">
        <div>
          <p className="aw-kicker">Verification workspace</p>
          <h1>
            Analyze <em>content.</em>
          </h1>
          <p className="aw-lede">
            Check a claim, explore an article, or look for signs of altered
            media.
          </p>
        </div>
        <img src={typewriter} alt="" width="900" height="450" />
      </div>

      <div role="tablist" aria-label="Analysis type" className="aw-tabs">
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

      {MODES.map(({ id, Feature }) => (
        <section
          key={id}
          role="tabpanel"
          id={"analysis-panel-" + id}
          aria-labelledby={"analysis-tab-" + id}
          hidden={id !== activeMode}
        >
          {(id === activeMode || openedModes.has(id)) && <Feature />}
        </section>
      ))}
    </div>
  );
}
