import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  ChevronDown,
  CircleDashed,
  Cpu,
  FileText,
  Film,
  Globe2,
  Image as ImageIcon,
  Layers,
  Link2,
  ScanEye,
  ScanText,
  Workflow,
} from "lucide-react";
import { useRef, useState, type KeyboardEvent } from "react";
import { Link } from "react-router-dom";
import book from "../assets/about-book.webp";
import { formatBytes } from "../utils/formatters";
import {
  MAX_CLAIM_CHARS,
  MAX_IMAGE_SIZE_BYTES,
  MAX_TEXT_CHARS,
  MAX_URL_CHARS,
  MAX_VIDEO_DURATION_SECONDS,
  MAX_VIDEO_SIZE_BYTES,
  MIN_CLAIM_CHARS,
  MIN_CLAIM_WORDS,
  MIN_NLP_ALPHA_TOKENS,
  MIN_TEXT_CHARS,
} from "../utils/validation";
import "./AboutProjectPage.css";

const modules = [
  {
    name: "NLP",
    icon: FileText,
    title: "Language analysis",
    copy: "Natural language processing (NLP) looks for patterns in the wording of a claim and identifies people and places. When sources are available, you can also compare the claim with published reports.",
    caption: "Example · Named entities",
    example: (
      <blockquote>
        “<mark>Ayesha Khan</mark> opened a new library in <mark>Lahore</mark> on
        Friday.”
      </blockquote>
    ),
    note: "Ayesha Khan is a person. Lahore is a place.",
  },
  {
    name: "Vision",
    icon: ScanEye,
    title: "Image and video analysis",
    copy: "Vision checks photos and selected video frames for signs of editing, including possible face manipulation. It also examines file metadata when available.",
    caption: "Example · Visual clues",
    example: (
      <blockquote>
        “Why does the face look <mark>sharper</mark> than the rest of the
        frame?”
      </blockquote>
    ),
    note: "Compression can also change image quality. Check the original file.",
  },
  {
    name: "OCR",
    icon: ScanText,
    title: "Text extraction",
    copy: "Optical character recognition (OCR) reads words in photos, screenshots and video frames. You can compare those words with the caption or claim that came with the file.",
    caption: "Example · Event poster",
    example: (
      <blockquote>
        “Library opening moved to <mark>Saturday</mark>.”
      </blockquote>
    ),
    note: "The caption says Friday. Check which announcement came later.",
  },
  {
    name: "Geolocation",
    short: "Location",
    icon: Globe2,
    title: "Mapping places",
    copy: "Geolocation turns place names in text and GPS data in photos into map coordinates. A report can mention a city even when the photograph was taken elsewhere.",
    caption: "Example · Place name",
    example: (
      <blockquote>
        “The library is in <mark>Lahore</mark>, Pakistan.”
      </blockquote>
    ),
    note: "The map can show the city even if the photo has no GPS data.",
  },
  {
    name: "Score fusion",
    short: "Scoring",
    icon: Layers,
    title: "Combining the scores",
    copy: "Score fusion combines the available results into one assessment. It adjusts the weights when a module is unavailable and avoids counting extracted text twice.",
    caption: "Default weights",
    example: (
      <div className="ap-weights">
        <div aria-hidden="true" />
        <span>
          NLP <strong>50%</strong>
        </span>
        <span>
          Vision <strong>35%</strong>
        </span>
        <span>
          OCR <strong>15%</strong>
        </span>
      </div>
    ),
    note: "These are starting weights. Each report shows which modules contributed.",
  },
];

const labels = [
  {
    icon: Cpu,
    name: "Trained model",
    copy: "A model learned patterns from training data and applied them to your submission.",
  },
  {
    icon: Workflow,
    name: "Baseline heuristic",
    copy: "A fallback rule produced this result while the trained model was unavailable.",
  },
  {
    icon: CircleDashed,
    name: "Model not loaded",
    copy: "The module could not run. Its absence does not lower the combined score.",
  },
];

const questions = [
  [
    "Does a score prove a claim is true?",
    "No. The score reflects patterns in language and media. Read the cited sources separately and check the original context before sharing a claim.",
  ],
  [
    "Why are some checks missing?",
    "Checks depend on the input and the models available. Media bias and loaded language results require their own classifiers. The report flags unavailable checks.",
  ],
  [
    "Can an edit go undetected?",
    "Yes. Video analysis samples frames, so a brief edit can fall between them. Compression and low resolution can also hide details or create misleading clues.",
  ],
];

const inputs = [
  {
    mode: "text",
    icon: FileText,
    label: "Text",
    limits: `English articles of ${MIN_TEXT_CHARS}–${MAX_TEXT_CHARS.toLocaleString("en-US")} characters with at least ${MIN_NLP_ALPHA_TOKENS} words. Short claims need at least ${MIN_CLAIM_CHARS} characters and ${MIN_CLAIM_WORDS} words, up to ${MAX_CLAIM_CHARS.toLocaleString("en-US")} characters.`,
  },
  {
    mode: "url",
    icon: Link2,
    label: "URL",
    limits: `Public HTTP or HTTPS links up to ${MAX_URL_CHARS.toLocaleString("en-US")} characters.`,
  },
  {
    mode: "image",
    icon: ImageIcon,
    label: "Image",
    limits: `JPEG, PNG or WebP up to ${formatBytes(MAX_IMAGE_SIZE_BYTES)}.`,
  },
  {
    mode: "video",
    icon: Film,
    label: "Video",
    limits: `MP4 or WebM up to ${formatBytes(MAX_VIDEO_SIZE_BYTES)} and ${MAX_VIDEO_DURATION_SECONDS / 60} minutes.`,
  },
];

function ModuleGuide() {
  const [active, setActive] = useState(0);
  const tabs = useRef<(HTMLButtonElement | null)[]>([]);
  const current = modules[active];
  function navigate(event: KeyboardEvent<HTMLButtonElement>) {
    let index;
    switch (event.key) {
      case "ArrowLeft":
        index = (active + modules.length - 1) % modules.length;
        break;
      case "ArrowRight":
        index = (active + 1) % modules.length;
        break;
      case "Home":
        index = 0;
        break;
      case "End":
        index = modules.length - 1;
        break;
      default:
        return;
    }
    event.preventDefault();
    setActive(index);
    tabs.current[index]?.focus();
  }
  return (
    <section className="ap-modules">
      <h2 id="module-heading">Pipeline modules</h2>
      <div className="aw-tabs" role="tablist" aria-labelledby="module-heading">
        {modules.map(({ name, short, icon: Icon }, index) => (
          <button
            key={name}
            id={"module-" + index}
            ref={(node) => {
              tabs.current[index] = node;
            }}
            role="tab"
            aria-selected={index === active}
            aria-controls="module-explanation"
            tabIndex={index === active ? 0 : -1}
            onClick={() => setActive(index)}
            onKeyDown={navigate}
          >
            <Icon size={19} />
            {short ? (
              <>
                <span className="ap-wide">{name}</span>
                <span className="ap-short">{short}</span>
              </>
            ) : (
              name
            )}
          </button>
        ))}
      </div>
      <div
        className="ap-panel"
        id="module-explanation"
        role="tabpanel"
        tabIndex={0}
        aria-labelledby={"module-" + active}
      >
        <div>
          <p className="aw-kicker">
            Module {String(active + 1).padStart(2, "0")} /{" "}
            {String(modules.length).padStart(2, "0")}
          </p>
          <h3>{current.title}</h3>
          <p>{current.copy}</p>
        </div>
        <figure>
          <figcaption>{current.caption}</figcaption>
          {current.example}
          <p>{current.note}</p>
        </figure>
      </div>
    </section>
  );
}

export function AboutProjectPage() {
  return (
    <div className="ap-guide">
      <div className="aw-intro">
        <div>
          <p className="aw-kicker">Project overview</p>
          <h1>
            About <em>sentilliQ.</em>
          </h1>
          <p className="aw-lede">
            sentilliQ helps you check claims against sources and spot signs of
            editing in images and videos.
          </p>
          <div className="ap-actions">
            <Link to="/analyze?mode=text">
              Start analysis <ArrowRight size={18} />
            </Link>
            <a href="#input-limits">
              Input limits <ArrowDown size={16} />
            </a>
          </div>
        </div>
        <img src={book} width="900" height="506" alt="" />
      </div>
      <ModuleGuide />
      <div className="ap-reading">
        <section>
          <h2>Result labels</h2>
          <dl>
            {labels.map(({ name, copy, icon: Icon }) => (
              <div key={name}>
                <dt>
                  <Icon size={19} />
                  {name}
                </dt>
                <dd>{copy}</dd>
              </div>
            ))}
          </dl>
        </section>
        <section>
          <h2>Known limitations</h2>
          {questions.map(([q, a], i) => (
            <details key={q} open={i === 0}>
              <summary>
                {q}
                <ChevronDown size={18} />
              </summary>
              <p>{a}</p>
            </details>
          ))}
        </section>
      </div>
      <section id="input-limits" tabIndex={-1}>
        <h2>Input limits</h2>
        {inputs.map(({ mode, icon: Icon, label, limits }) => (
          <Link key={mode} to={"/analyze?mode=" + mode}>
            <strong>
              <Icon size={18} />
              {label}
            </strong>
            <span>{limits}</span>
            <ArrowUpRight size={19} />
          </Link>
        ))}
      </section>
    </div>
  );
}
