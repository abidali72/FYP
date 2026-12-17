import {
  ArrowRight,
  ArrowUpRight,
  BadgeCheck,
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
import "./LandingPage.css";

const tools = [
  {
    mode: "text",
    title: "Text analysis",
    icon: FileText,
    copy: "Check claims against sources and explore language bias.",
  },
  {
    mode: "url",
    title: "URL analysis",
    icon: Globe2,
    copy: "Inspect the text and images behind an article link.",
  },
  {
    mode: "image",
    title: "Image forensics",
    icon: ScanLine,
    copy: "Extract embedded text and look for signs of editing.",
  },
  {
    mode: "video",
    title: "Video forensics",
    icon: Film,
    copy: "Examine key frames for signs of manipulation.",
  },
] as const;

const steps = [
  [
    "Choose your material",
    "Paste a claim or article link, or upload a public image or video.",
  ],
  [
    "Examine the evidence",
    "Compare text with published sources or inspect visual clues in the media.",
  ],
  [
    "Review the report",
    "Read the findings, check the sources, and see where the evidence falls short.",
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
  const header = useRef<HTMLElement>(null);
  const toolsToggle = useRef<HTMLButtonElement>(null);
  const menuToggle = useRef<HTMLButtonElement>(null);
  const compact = useMediaQuery("(max-width: 980px)");

  useEffect(() => {
    setOpen(null);
  }, [compact]);

  useEffect(() => {
    if (!open) return;
    function dismiss(event: Event) {
      const region =
        open === "tools" ? toolsToggle.current?.parentElement : header.current;
      if (!region?.contains(event.target as Node)) setOpen(null);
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

  return (
    <header
      className="site-header sq-header"
      ref={header}
      onClick={(event) => {
        if ((event.target as Element).closest("a")) setOpen(null);
      }}
    >
      <div className="sq-width sq-bar">
        <Wordmark />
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
          <Link className="sq-signin" to="/account">
            Sign in
          </Link>
        </nav>
        <Link to="/workspace" className="sq-button sq-dashboard">
          Open workspace <ArrowUpRight size={17} />
        </Link>
      </div>
    </header>
  );
}

export function LandingPage() {
  return (
    <div className="sq-landing" id="top">
      <a className="sq-skip" href="#main-content">
        Skip to main content
      </a>
      <SiteHeader />
      <main className="sq-width" id="main-content">
        <section className="sq-hero" aria-labelledby="intro-heading">
          <div className="sq-intro">
            <p className="sq-eyebrow">AI-powered media verification</p>
            <h1 id="intro-heading">
              See beyond
              <br />
              the <em>headline.</em>
            </h1>
            <p className="sq-description">
              Verify claims, trace sources, and spot signs of manipulation
              across text, images, and video.
            </p>
            <div className="sq-actions">
              <Link to="/analyze" className="sq-button sq-primary">
                Start analyzing <ArrowRight size={19} />
              </Link>
              <a href="#sample-report" className="sq-button sq-secondary">
                <FileSearch size={18} />
                View sample report
              </a>
            </div>
          </div>
          <div className="sq-art" aria-hidden="true">
            <img src={illustration} alt="" width="1402" height="1122" />
          </div>
        </section>
        <section className="sq-tools" aria-label="Analysis tools">
          {tools.map(({ mode, title, copy, icon: Icon }) => (
            <Link key={mode} to={"/analyze?mode=" + mode} className="sq-tool">
              <div>
                <Icon size={29} strokeWidth={1.7} />
                <ArrowUpRight size={19} />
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
            <h2 id="guide-heading">How it works</h2>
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
          <article
            className="sq-report"
            id="sample-report"
            aria-label="Sample report"
            tabIndex={-1}
          >
            <div>
              <FileSearch size={19} />
              Sample report
            </div>
            <h3>“Islamabad is the capital of Pakistan.”</h3>
            <strong>
              <BadgeCheck size={18} />
              Supported
            </strong>
            <p>
              The source identifies Islamabad as Pakistan’s capital and
              describes its location near Rawalpindi.
            </p>
            <a
              href="https://en.wikipedia.org/wiki/Islamabad"
              target="_blank"
              rel="noreferrer"
            >
              Wikipedia · Islamabad <ArrowUpRight size={16} />
            </a>
            <small>
              This example shows one finding. Always review the original source
              before sharing a claim.
            </small>
          </article>
        </section>
      </main>
      <footer className="sq-width sq-footer">
        <Wordmark />
        <Link to="/about">Methods and limitations</Link>
        <Link to="/workspace">
          Workspace <ArrowUpRight size={15} />
        </Link>
      </footer>
    </div>
  );
}
