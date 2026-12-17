import { ChevronDown, Menu, UserRound, X } from "lucide-react";
import { useEffect, useRef, useState, type MouseEvent } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { BrandMark } from "../assets/BrandMark";
import { ConnectionBadge } from "../components/common/ConnectionBadge";
import { ThemeToggle } from "../components/common/ThemeToggle";
import type { BackendHealthState } from "../hooks";
import { useMediaQuery } from "../hooks/useMediaQuery";
import { PRIMARY_NAV_ITEMS } from "./navigation";

const mainLinks = ["/workspace", "/analyze", "/intelligence", "/history"];
const moreLinks = PRIMARY_NAV_ITEMS.filter(
  ({ to }) => !mainLinks.includes(to) && to !== "/account",
);

export function AnalysisHeader({ health }: { health: BackendHealthState }) {
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const compact = useMediaQuery("(max-width: 980px)");
  const { pathname } = useLocation();

  useEffect(() => {
    setOpen(false);
  }, [compact, pathname]);

  useEffect(() => {
    if (!open) return;
    function dismiss(event: Event) {
      if (!menu.current?.contains(event.target as Node)) setOpen(false);
    }
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setOpen(false);
        trigger.current?.focus();
      }
    }
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("focusin", dismiss);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("focusin", dismiss);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  function followLink(event: MouseEvent<HTMLAnchorElement>) {
    setOpen(false);
    if (
      event.currentTarget.pathname === pathname &&
      !event.metaKey &&
      !event.ctrlKey &&
      !event.shiftKey &&
      !event.altKey
    ) {
      window.scrollTo({
        top: 0,
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "instant"
          : "smooth",
      });
    }
  }

  const links = mainLinks.map((to) => {
    const item = PRIMARY_NAV_ITEMS.find((item) => item.to === to)!;
    const Icon = item.icon;
    return (
      <NavLink key={to} to={to} onClick={followLink}>
        <Icon size={17} aria-hidden="true" />
        {to === "/intelligence" ? "Intelligence" : item.label}
      </NavLink>
    );
  });

  return (
    <header className="site-header aw-header">
      <div className="aw-bar">
        <Link to="/" className="aw-brand" aria-label="sentilliQ home">
          <BrandMark size={37} />
          sentilliQ
        </Link>
        <nav aria-label="Primary navigation">
          <div className="aw-links">{links}</div>
          <div className="aw-menu" ref={menu}>
            <button
              type="button"
              ref={trigger}
              aria-expanded={open}
              aria-controls="workspace-links"
              onClick={() => setOpen(!open)}
            >
              <span className="aw-more">
                More <ChevronDown size={15} />
              </span>
              <span className="aw-mobile">
                <span className="sr-only">
                  {open ? "Close" : "Open"} navigation menu
                </span>
                {open ? <X size={22} /> : <Menu size={22} />}
              </span>
            </button>
            <div id="workspace-links" hidden={!open}>
              <div className="aw-mobile">
                {links}
                <NavLink
                  to="/account"
                  className="aw-mobile-account"
                  onClick={followLink}
                >
                  <UserRound size={17} aria-hidden="true" />
                  Account
                </NavLink>
              </div>
              {moreLinks.map(({ label, to, icon: Icon }) => (
                <NavLink key={to} to={to} onClick={followLink}>
                  <Icon size={17} />
                  {label}
                </NavLink>
              ))}
              <div className="aw-mobile">
                <ThemeToggle />
              </div>
            </div>
          </div>
        </nav>
        <div className="aw-utilities">
          <ConnectionBadge
            connectionState={health.connectionState}
            onRefresh={health.refresh}
          />
          <ThemeToggle className="aw-theme" />
          <NavLink
            className="aw-account"
            onClick={followLink}
            to="/account"
            aria-label="Account"
            title="Account"
          >
            <UserRound size={19} />
          </NavLink>
        </div>
      </div>
    </header>
  );
}
