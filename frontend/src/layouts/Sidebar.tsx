import { PanelLeftClose, PanelLeftOpen, X } from "lucide-react";
import { useEffect } from "react";
import { NavLink } from "react-router-dom";
import { BrandMark } from "../assets/BrandMark";
import { cn } from "../utils";
import { PRIMARY_NAV_ITEMS } from "./navigation";

export interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

function SidebarNavContent({
  collapsed,
  onNavigate,
}: {
  collapsed: boolean;
  onNavigate?: () => void;
}) {
  return (
    <div className="flex h-full flex-col">
      <NavLink
        to="/"
        aria-label="sentilliQ home"
        onClick={onNavigate}
        className={cn(
          "flex items-center gap-3 border-b border-border-subtle px-4 py-4",
          collapsed && "justify-center px-2",
        )}
      >
        <BrandMark size={28} />
        {!collapsed && (
          <div className="min-w-0">
            <h1 className="font-display text-base font-semibold leading-tight text-ink">
              sentilliQ
            </h1>
          </div>
        )}
      </NavLink>

      <nav
        aria-label="Primary navigation"
        className="flex-1 space-y-1 px-2.5 py-4"
      >
        {PRIMARY_NAV_ITEMS.map(({ to, label, end, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            title={collapsed ? label : undefined}
            className={({ isActive }) =>
              cn(
                "group flex items-center gap-3 rounded-r-md border-l-2 px-2.5 py-2 text-sm font-medium transition-colors",
                "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent",
                collapsed && "justify-center px-2",
                isActive
                  ? "border-accent bg-elevated/80 text-ink"
                  : "border-transparent text-ink-secondary hover:bg-elevated/50 hover:text-ink",
              )
            }
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            {!collapsed && <span className="truncate">{label}</span>}
          </NavLink>
        ))}
      </nav>
    </div>
  );
}

export function Sidebar({
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  useEffect(() => {
    if (!mobileOpen) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onCloseMobile();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [mobileOpen, onCloseMobile]);

  return (
    <>
      <aside
        aria-label="Workspace sidebar"
        className={cn(
          "hidden shrink-0 flex-col border-r border-border-subtle bg-surface transition-[width] duration-200 lg:flex",
          collapsed ? "w-[4.5rem]" : "w-64",
        )}
      >
        <SidebarNavContent collapsed={collapsed} />
        <div className="border-t border-border-subtle p-2">
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-expanded={!collapsed}
            className={cn(
              "flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-xs font-medium text-ink-muted transition-colors hover:bg-elevated hover:text-ink",
              collapsed && "justify-center px-2",
            )}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
            ) : (
              <>
                <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
                <span>Collapse</span>
              </>
            )}
          </button>
        </div>
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            aria-hidden="true"
            onClick={onCloseMobile}
            className="fixed inset-0 bg-ink/50"
          />
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Navigation menu"
            className="relative z-50 flex h-full w-64 max-w-[85vw] flex-col border-r border-border-subtle bg-surface shadow-lg"
          >
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
              className="absolute right-3 top-3.5 inline-flex h-11 w-11 items-center justify-center rounded-md text-ink-muted hover:bg-elevated hover:text-ink sm:h-8 sm:w-8"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
            <SidebarNavContent collapsed={false} onNavigate={onCloseMobile} />
          </div>
        </div>
      )}
    </>
  );
}
