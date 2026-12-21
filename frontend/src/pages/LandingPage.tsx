import {
  ArrowRight,
  ArrowUpRight,
  ArrowDown,
  BookOpen,
  Image as ImageIcon,
  Plus,
  ShieldCheck,
  ShieldQuestion,
  ShieldX,
  ChevronDown,
  FileSearch,
  FileText,
  Film,
  Globe2,
  Menu,
  ScanLine,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { BrandMark } from "../assets/BrandMark";
import { useMediaQuery } from "../hooks/useMediaQuery";
import illustration from "../assets/editorial-eye.webp";
import { AnalysisStart } from "../features/analysis/AnalysisStart";
import { ThemeToggle } from "../components/common/ThemeToggle";
import "./LandingPage.css";

const tools = [
  {
    mode: "text",
    title: "Text analysis",
    icon: FileText,
    copy: "Compare a claim or article with published sources.",
  },
  {
    mode: "url",
    title: "URL analysis",
    icon: Globe2,
    copy: "Check the claims and images on a public webpage.",
  },
  {
    mode: "image",
    title: "Image forensics",
    icon: ScanLine,
    copy: "Read text in a photo and look for signs of editing.",
  },
  {
    mode: "video",
    title: "Video forensics",
    icon: Film,
    copy: "Inspect video frames for signs of manipulation.",
  },
] as const;

const steps = [
  [
    "Add a claim, link or file",
    "Review your input in Analyze. Add a caption or a source if it helps explain the context.",
  ],
  [
    "Follow the evidence",
    "See which sources agree or disagree with a claim. For photos and videos, inspect any signs of editing.",
  ],
  [
    "Read the verdict",
    "Check what the evidence supports, what it contradicts and which questions are still open.",
  ],
];

function Wordmark() {
  return (
    <a className="sq-wordmark" href="#top" aria-label="sentilliQ home">
      <BrandMark size={37} />
      sentilliQ
    </a>
  );
}

function SiteHeader() {
  const [open, setOpen] = useState<"tools" | "menu" | null>(null);
  const navigation = useRef<HTMLElement>(null);
  const toolsToggle = useRef<HTMLButtonElement>(null);
  const menuToggle = useRef<HTMLButtonElement>(null);
  const compact = useMediaQuery("(max-width: 1080px)");

  useEffect(() => {
    setOpen(null);
  }, [compact]);

  useEffect(() => {
    if (!open) return;
    function dismiss(event: Event) {
      const target = event.target as Node;
      if (open === "menu" && menuToggle.current?.contains(target)) return;
      const region =
        open === "tools"
          ? toolsToggle.current?.parentElement
          : navigation.current;
      if (!region?.contains(target)) setOpen(null);
    }
    function escape(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      (open === "menu" ? menuToggle : toolsToggle).current?.focus();
      setOpen(null);
    }
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("focusin", dismiss);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("focusin", dismiss);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  const workspace = (
    <Link
      to="/workspace"
      className="sq-button sq-dashboard"
      aria-label="Open workspace"
    >
      {compact ? "Workspace" : "Open workspace"} <ArrowUpRight size={17} />
    </Link>
  );
  return (
    <header
      className="site-header sq-header"
      onClick={(event) => {
        if ((event.target as Element).closest("a")) setOpen(null);
      }}
    >
      <div className="sq-width sq-bar">
        <Wordmark />
        {compact && workspace}
        <button
          ref={menuToggle}
          className="sq-menu-toggle"
          aria-label={open === "menu" ? "Close menu" : "Open menu"}
          aria-controls="site-menu"
          aria-expanded={open === "menu"}
          onClick={() => setOpen(open === "menu" ? null : "menu")}
        >
          {open === "menu" ? <X /> : <Menu />}
        </button>
        <nav
          ref={navigation}
          id="site-menu"
          aria-label="Main navigation"
          className={open === "menu" ? "is-open" : ""}
        >
          <div className="sq-tool-menu">
            <button
              ref={toolsToggle}
              aria-expanded={open === "tools"}
              aria-controls="tool-links"
              onClick={() => setOpen(open === "tools" ? null : "tools")}
            >
              Tools <ChevronDown size={15} />
            </button>
            <div id="tool-links" className={open === "tools" ? "is-open" : ""}>
              {tools.map(({ mode, title, icon: Icon }) => (
                <Link to={"/analyze?mode=" + mode} key={mode}>
                  <Icon size={18} />
                  {title}
                </Link>
              ))}
            </div>
          </div>
          <a href="#how-it-works">How it works</a>
          <Link to="/intelligence">Intelligence</Link>
          <Link to="/about">About</Link>
          <div className="sq-theme">
            <span>Appearance</span>
            <ThemeToggle />
          </div>
          <Link className="sq-signin" to="/account">
            Sign in
          </Link>
        </nav>
        {!compact && workspace}
      </div>
    </header>
  );
}

function ToolIllustration({ mode }: { mode: (typeof tools)[number]["mode"] }) {
  return (
    <svg
      className="sq-glyph"
      viewBox="0 0 82 64"
      width="82"
      height="64"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <defs>
        <pattern
          id={"dots-" + mode}
          width="4"
          height="4"
          patternUnits="userSpaceOnUse"
        >
          <circle cx="2" cy="2" r="1" fill="currentColor" stroke="none" />
        </pattern>
      </defs>
      <circle
        cx="37"
        cy="33"
        r="28"
        fill={"url(#dots-" + mode + ")"}
        stroke="none"
      />
      <path d="M4 11h8m-4-4v8m62 35h7m-3.5-3.5v7" strokeWidth="1.5" />
      <g className="sq-sheet" fill="var(--surface)">
        {mode === "text" && (
          <>
            <path d="m14 13 34-8 11 46-34 8z" fill="var(--blue)" />
            <path d="M25 7h26l10 10v38H25zM51 7v10h10" />
            <path d="M32 18h11M32 24h21M32 39h15M32 45h19" />
            <path d="M32 31h23" strokeWidth="5" />
          </>
        )}
        {mode === "url" && (
          <>
            <rect
              x="10"
              y="12"
              width="51"
              height="38"
              rx="4"
              fill="var(--blue)"
            />
            <rect x="14" y="8" width="51" height="38" rx="4" />
            <path d="M14 18h51m-45-5h.3m4 0h.3m4 0h.3M21 26h16m-16 6h11" />
            <circle cx="55" cy="40" r="17" />
            <ellipse cx="55" cy="40" rx="7" ry="17" />
            <path d="M38 40h34m-31-9q14 5 28 0m-28 18q14-5 28 0" />
          </>
        )}
        {mode === "image" && (
          <>
            <path d="m12 18 49-11 9 38-49 11z" fill="var(--blue)" />
            <rect x="14" y="14" width="51" height="40" rx="2" />
            <path d="M19 19h41v28H19z" />
            <circle cx="29" cy="28" r="4" />
            <path d="m19 43 12-9 6 5 14-15 9 10v13H19Z" fill="var(--blue)" />
            <path d="m37 40 6 5" stroke="var(--surface)" />
          </>
        )}
        {mode === "video" && (
          <>
            <path d="M15 16h51v38H15z" fill="var(--blue)" />
            <rect x="11" y="11" width="56" height="39" rx="3" />
            <path d="M11 18h56M11 43h56M18 11v7m9-7v7m8-7v7m8-7v7m8-7v7m9-7v7M18 43v7m9-7v7m8-7v7m8-7v7m8-7v7m9-7v7" />
            <path d="M34 23v15l13-7.5z" fill="var(--blue)" />
          </>
        )}
      </g>
    </svg>
  );
}

const examples = [
  {
    label: "Supported",
    icon: ShieldCheck,
    claim: "Islamabad is the capital of Pakistan.",
    detail:
      "The source names Islamabad as Pakistan’s capital. It directly supports the claim.",
  },
  {
    label: "Refuted",
    icon: ShieldX,
    claim: "Karachi is the capital of Pakistan.",
    detail:
      "The source names Islamabad as the current capital, which contradicts the claim about Karachi.",
  },
  {
    label: "Unverified",
    icon: ShieldQuestion,
    claim: "This photo was taken in Islamabad yesterday.",
    detail:
      "A city profile can’t establish where or when someone took a photo. The original image or a dated source could help.",
  },
] as const;

function ReportPreview() {
  const [selected, setSelected] = useState(0);
  const { claim, detail, label, icon: Icon } = examples[selected];
  return (
    <article
      className="sq-report"
      id="sample-report"
      aria-label="Sample report"
      tabIndex={-1}
    >
      <div className="sq-caption">
        <FileSearch size={18} /> Sample report
      </div>
      <div
        className="sq-switch"
        role="group"
        aria-label="Compare example verdicts"
      >
        {examples.map((item, i) => (
          <button
            type="button"
            key={item.label}
            aria-pressed={selected === i}
            aria-controls="example-finding"
            onClick={() => setSelected(i)}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div id="example-finding" aria-live="polite" aria-atomic="true">
        <h3>“{claim}”</h3>
        <strong data-verdict={label}>
          <Icon size={18} /> {label}
        </strong>
        <p>{detail}</p>
      </div>
      <div className="sq-source">
        <a
          href="https://en.wikipedia.org/wiki/Islamabad"
          target="_blank"
          rel="noreferrer"
        >
          <BookOpen size={16} /> Wikipedia · Islamabad{" "}
          <ArrowUpRight size={15} />
        </a>
        <Link
          to="/analyze?mode=text"
          state={{ workspaceDraft: { mode: "text", content: claim } }}
        >
          Try this claim <ArrowRight size={16} />
        </Link>
      </div>
    </article>
  );
}

function EditorialEye() {
  return (
    <div
      className="sq-art"
      aria-hidden="true"
      onPointerMove={(event) => {
        if (event.pointerType !== "mouse") return;
        const art = event.currentTarget;
        const rect = art.getBoundingClientRect();
        art.style.setProperty("--lens-x", event.clientX - rect.left + "px");
        art.style.setProperty("--lens-y", event.clientY - rect.top + "px");
      }}
    >
      <div className="sq-collage">
        <img src={illustration} alt="" width="1402" height="1122" />
        <div className="sq-lens">
          <img src={illustration} alt="" width="1402" height="1122" />
        </div>
      </div>
    </div>
  );
}

const questions = [
  [
    "Does unverified mean false?",
    "An unverified claim still needs evidence. A refuted claim has evidence that contradicts it. Check the linked sources before deciding what to share.",
  ],
  [
    "What does the credibility score mean?",
    "The score summarizes risk signals across the material you submitted. A score of 80% doesn’t mean that 80% of the statements are true. Read the individual findings for that detail.",
  ],
  [
    "Can an image be misleading without being edited?",
    "Yes. A genuine photo can be shared with a misleading date, location or caption. Include the caption when you upload the image so those claims can be checked too.",
  ],
  [
    "What happens to my submission?",
    "Reports can include submitted or extracted text and location data. External services may receive excerpts or place names during a search. Use public material and remove saved reports from History when you’re done.",
  ],
];

export function LandingPage() {
  return (
    <div className="sq-landing" id="top">
      <a className="sq-skip" href="#main-content">
        Skip to main content
      </a>
      <SiteHeader />
      <main id="main-content" className="sq-width">
        <section className="sq-hero" aria-labelledby="intro-heading">
          <div className="sq-intro">
            <p className="sq-eyebrow">AI-powered media verification</p>
            <h1 id="intro-heading">
              See beyond
              <br />
              the <em>headline.</em>
            </h1>
            <p className="sq-description">
              Check claims against sources and spot signs of manipulation in
              images and video.
            </p>
            <AnalysisStart variant="landing" />
            <div className="sq-actions">
              <Link to="/analyze?mode=image">
                <ImageIcon size={17} />
                Image
              </Link>
              <Link to="/analyze?mode=video">
                <Film size={17} />
                Video
              </Link>
              <a href="#sample-report">
                <FileSearch size={17} />
                View sample report <ArrowDown size={15} />
              </a>
            </div>
          </div>
          <EditorialEye />
        </section>
        <section className="sq-tools" aria-label="Analysis tools">
          {tools.map(({ mode, title, copy }) => (
            <Link key={mode} to={"/analyze?mode=" + mode} className="sq-tool">
              <div>
                <ToolIllustration mode={mode} />
                <ArrowUpRight size={20} />
              </div>
              <h2>{title}</h2>
              <p>{copy}</p>
            </Link>
          ))}
        </section>
        <section
          className="sq-guide"
          id="how-it-works"
          aria-labelledby="guide-heading"
        >
          <div>
            <p className="sq-eyebrow">Verification guide</p>
            <h2 id="guide-heading">
              How it <em>works.</em>
            </h2>
            <ol>
              {steps.map(([title, copy], index) => (
                <li key={title}>
                  <span aria-hidden="true">0{index + 1}</span>
                  <div>
                    <h3>{title}</h3>
                    <p>{copy}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <ReportPreview />
        </section>
        <section className="sq-faq" aria-labelledby="faq-heading">
          <div>
            <h2 id="faq-heading">
              Common <em>questions.</em>
            </h2>
            <Link to="/about">
              Methods and limitations <ArrowUpRight size={16} />
            </Link>
          </div>
          <div>
            {questions.map(([title, answer]) => (
              <details key={title}>
                <summary>
                  {title}
                  <Plus size={20} />
                </summary>
                <p>{answer}</p>
              </details>
            ))}
          </div>
        </section>
      </main>
      <footer className="sq-width sq-footer">
        <Wordmark />
        <Link to="/workspace">
          Workspace <ArrowUpRight size={15} />
        </Link>
        <Link className="sq-button sq-primary" to="/analyze">
          Start analyzing <ArrowRight size={16} />
        </Link>
      </footer>
    </div>
  );
}
