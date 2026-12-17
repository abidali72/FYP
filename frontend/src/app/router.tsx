import {
  Suspense,
  lazy,
  useLayoutEffect,
  useRef,
  type ComponentType,
} from "react";
import {
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigationType,
} from "react-router-dom";
import { LoadingState } from "../components/ui";
import { DashboardLayout } from "../layouts";
import { NotFoundPage } from "../pages/NotFoundPage";
import { LandingPage } from "../pages/LandingPage";
import { OverviewDashboardPage } from "../pages/OverviewDashboardPage";

function lazyPage<
  TModule extends Record<string, unknown>,
  TKey extends keyof TModule,
>(loader: () => Promise<TModule>, exportName: TKey) {
  return lazy(async () => {
    const mod = await loader();
    return {
      default: mod[exportName] as ComponentType<Record<string, never>>,
    };
  });
}

const AnalysisWorkspacePage = lazyPage(
  () => import("../pages/AnalysisWorkspacePage"),
  "AnalysisWorkspacePage",
);
const AnalysisResultsPage = lazyPage(
  () => import("../pages/AnalysisResultsPage"),
  "AnalysisResultsPage",
);
const GeographicalDashboardPage = lazyPage(
  () => import("../pages/GeographicalDashboardPage"),
  "GeographicalDashboardPage",
);
const HistoryPage = lazyPage(
  () => import("../pages/HistoryPage"),
  "HistoryPage",
);
const AboutProjectPage = lazyPage(
  () => import("../pages/AboutProjectPage"),
  "AboutProjectPage",
);
const AccountPage = lazyPage(
  () => import("../pages/AccountPage"),
  "AccountPage",
);
const IntelligencePage = lazyPage(
  () => import("../pages/IntelligencePage"),
  "IntelligencePage",
);

function RouteElement({ component: Component }: { component: ComponentType }) {
  return (
    <Suspense
      fallback={
        <LoadingState
          title="Loading view"
          description="Preparing analysis workspace module."
        />
      }
    >
      <Component />
    </Suspense>
  );
}

export function AppRoutes() {
  const { pathname, hash } = useLocation();
  const navigation = useNavigationType();
  const previousPath = useRef(pathname);
  useLayoutEffect(() => {
    // Leave history traversal, section links and query-only tab changes alone.
    if (previousPath.current !== pathname && navigation !== "POP" && !hash) {
      window.scrollTo(0, 0);
    }
    previousPath.current = pathname;
  }, [pathname, hash, navigation]);

  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route element={<DashboardLayout />}>
        <Route path="/workspace" element={<OverviewDashboardPage />} />
        <Route path="/verify" element={<Navigate to="/analyze" replace />} />
        <Route
          path="/analyze"
          element={<RouteElement component={AnalysisWorkspacePage} />}
        />
        {["text", "url", "image", "video"].map((mode) => (
          <Route
            key={mode}
            path={"/analyze/" + mode}
            element={<Navigate to={"/analyze?mode=" + mode} replace />}
          />
        ))}
        <Route
          path="/results"
          element={<RouteElement component={AnalysisResultsPage} />}
        />
        <Route
          path="/results/:analysisId"
          element={<RouteElement component={AnalysisResultsPage} />}
        />
        <Route
          path="/map"
          element={<RouteElement component={GeographicalDashboardPage} />}
        />
        <Route
          path="/history"
          element={<RouteElement component={HistoryPage} />}
        />
        <Route
          path="/about"
          element={<RouteElement component={AboutProjectPage} />}
        />
        <Route
          path="/account"
          element={<RouteElement component={AccountPage} />}
        />
        <Route
          path="/intelligence"
          element={<RouteElement component={IntelligencePage} />}
        />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
