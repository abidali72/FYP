import { RefreshCw } from "lucide-react";
import {
  Button,
  ErrorAlert,
  StatCard,
  type StatStatus,
} from "../../components/ui";
import { useDashboardTelemetry } from "../../hooks";
import { API_BASE_URL } from "../../services";
import { formatLatency, formatTimestamp } from "../../utils";

export function SystemReadinessOverview() {
  const telemetry = useDashboardTelemetry();
  const connectionState = telemetry?.connectionState ?? "offline";
  const health = telemetry?.health ?? null;
  const readiness = telemetry?.readiness ?? null;
  const lastCheckedAt = telemetry?.lastCheckedAt ?? null;

  const apiValue =
    connectionState === "checking"
      ? "Checking"
      : connectionState === "online"
        ? "Connected"
        : connectionState === "degraded"
          ? "Degraded"
          : "Offline";

  const apiStatus: StatStatus =
    connectionState === "online"
      ? "ok"
      : connectionState === "degraded"
        ? "warn"
        : connectionState === "checking"
          ? "neutral"
          : "error";

  const apiMeta = health ? `v${health.version} · ${health.environment}` : "—";

  const dbStatus = readiness?.checks.database ?? null;
  const dbValue =
    connectionState === "checking"
      ? "Checking"
      : dbStatus === "connected"
        ? "Connected"
        : "Unavailable";

  const dbStatStatus: StatStatus =
    connectionState === "checking"
      ? "neutral"
      : dbStatus === "connected"
        ? "ok"
        : "error";

  const dbMeta =
    dbStatus === "connected"
      ? `${formatLatency(readiness?.checks.database_latency_ms)} ping`
      : "—";

  const registryStatus = readiness?.checks.model_registry ?? null;
  const modelsRegistered = readiness?.models_registered ?? 0;
  const inference = readiness?.checks.inference;
  const modelsValue =
    inference === "unavailable"
      ? "Inference unavailable"
      : registryStatus === "loaded"
        ? `${modelsRegistered} registered`
        : registryStatus === "missing"
          ? "Registry missing"
          : "Unknown";

  const modelsStatStatus: StatStatus =
    inference === "unavailable"
      ? "error"
      : registryStatus === "loaded"
        ? "ok"
        : registryStatus === "missing"
          ? "warn"
          : "neutral";

  const modelsMeta =
    inference === "ready" ? "Core inference verified" : "Inference unverified";

  return (
    <section aria-labelledby="status-heading" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 id="status-heading" className="text-sm font-semibold text-ink">
          Status
        </h3>

        <div className="flex items-center gap-3">
          {lastCheckedAt && (
            <span className="font-mono text-xs tabular-nums text-ink-muted">
              Checked {formatTimestamp(lastCheckedAt)}
            </span>
          )}
          {telemetry && (
            <Button
              variant="outline"
              size="sm"
              onClick={telemetry.refresh}
              isLoading={connectionState === "checking"}
              leftIcon={
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              }
            >
              Refresh
            </Button>
          )}
        </div>
      </div>

      {connectionState === "offline" && (
        <ErrorAlert
          title="Can't reach the backend"
          message={`Couldn't reach the backend at ${API_BASE_URL}.`}
          onRetry={telemetry?.refresh}
        />
      )}

      <div className="grid gap-4 sm:grid-cols-3">
        <StatCard
          label="API"
          value={apiValue}
          status={apiStatus}
          meta={apiMeta}
        />
        <StatCard
          label="Database"
          value={dbValue}
          status={dbStatStatus}
          meta={dbMeta}
        />
        <StatCard
          label="Models"
          value={modelsValue}
          status={modelsStatStatus}
          meta={modelsMeta}
        />
      </div>
    </section>
  );
}
