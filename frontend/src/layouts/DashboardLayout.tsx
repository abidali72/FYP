import { useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { BackendTelemetryContext, useBackendHealth } from "../hooks";
import { AnalysisHeader } from "./AnalysisHeader";
import "./AnalysisWorkspace.css";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";

export function DashboardLayout() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const location = useLocation();
  const backendHealth = useBackendHealth();

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [location.pathname]);

  if (
    /^\/(workspace|analyze|intelligence|about|history|account|map|results(?:\/[^/]+)?)\/?$/.test(
      location.pathname,
    )
  ) {
    return (
      <BackendTelemetryContext.Provider value={backendHealth}>
        <div className="aw-shell">
          <a className="sq-skip" href="#main-content">
            Skip to main content
          </a>
          <AnalysisHeader health={backendHealth} />
          <main id="main-content" className="aw-main">
            <Outlet />
          </main>
        </div>
      </BackendTelemetryContext.Provider>
    );
  }

  return (
    <BackendTelemetryContext.Provider value={backendHealth}>
      <div className="flex min-h-screen bg-canvas text-ink">
        <a
          href="#main-content"
          className="sr-only z-50 rounded-md bg-accent px-3 py-2 text-xs font-medium text-white focus:not-sr-only focus:fixed focus:left-4 focus:top-4 dark:text-slate-950"
        >
          Skip to main content
        </a>

        <Sidebar
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((prev) => !prev)}
          mobileOpen={mobileMenuOpen}
          onCloseMobile={() => setMobileMenuOpen(false)}
        />

        <div className="flex min-w-0 flex-1 flex-col">
          <Header
            mobileMenuOpen={mobileMenuOpen}
            onOpenMobileMenu={() => setMobileMenuOpen(true)}
            backendHealth={backendHealth}
          />

          <main
            id="main-content"
            className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 lg:px-8"
          >
            <Outlet />
          </main>
        </div>
      </div>
    </BackendTelemetryContext.Provider>
  );
}
