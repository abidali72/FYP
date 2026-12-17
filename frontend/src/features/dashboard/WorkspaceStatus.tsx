import {
  BookOpenCheck,
  ChevronDown,
  Globe2,
  Languages,
  Layers,
  ScanEye,
  ScanText,
} from "lucide-react";
import { useDashboardTelemetry } from "../../hooks";
import { formatLatency, formatTimestamp } from "../../utils";

export function WorkspaceStatus() {
  const telemetry = useDashboardTelemetry();
  const { health, readiness, lastCheckedAt, connectionState } = telemetry ?? {};
  const checking = connectionState === "checking";
  const checks = readiness?.checks;
  const roles = readiness?.registered_roles;
  const registry = checks?.model_registry === "loaded";
  const count = readiness?.models_registered ?? 0;
  const inference = checks?.inference;
  const excluded = checking
    ? "Checking"
    : !readiness
      ? "Unavailable"
      : !registry
        ? "Registry missing"
        : inference === "unavailable"
          ? "Check failed"
          : null;
  function model(
    registered: boolean | undefined,
    detail: string,
    missing: string,
  ) {
    if (excluded)
      return {
        status: excluded,
        detail: checking
          ? "Waiting for status"
          : !readiness
            ? "No readiness data"
            : !registry
              ? "Model registry not found"
              : "Core inference check failed",
      };
    if (registered === undefined && count > 0)
      return { status: "Unknown", detail: "Model roles unavailable" };
    if (!registered || !count)
      return { status: "Model unavailable", detail: missing };
    return { status: "Registered", detail };
  }
  const rows = [
    {
      name: "NLP classification",
      icon: Languages,
      ...model(
        roles?.includes("nlp_credibility"),
        "Text credibility",
        "No trained model loaded",
      ),
    },
    {
      name: "Vision classification",
      icon: ScanEye,
      ...model(
        roles?.some(
          (role) =>
            role === "vision_manipulation" || role === "vision_deepfake",
        ),
        [
          roles?.includes("vision_manipulation") ? "Editing" : null,
          roles?.includes("vision_deepfake") ? "Deepfakes" : null,
        ]
          .filter(Boolean)
          .join(" · "),
        "Image checks (ELA, EXIF) only",
      ),
    },
    {
      name: "Source verification",
      icon: BookOpenCheck,
      ...model(
        roles?.some((role) => role.startsWith("verification_")),
        [
          roles?.includes("verification_embedder") ? "Embeddings" : null,
          roles?.some((role) => role.startsWith("verification_nli"))
            ? "NLI"
            : null,
          roles?.includes("verification_reranker") ? "Reranking" : null,
        ]
          .filter(Boolean)
          .join(" · ") || "Evidence retrieval",
        "No verification models registered",
      ),
    },
  ];
  return (
    <section className="ws-panel ws-status">
      <header>
        <h2>Model status</h2>
        <small>
          {checking
            ? "Checking"
            : registry
              ? `${count} registered`
              : "Unavailable"}
        </small>
      </header>
      <ul>
        {rows.map(({ name, icon: Icon, status, detail }) => (
          <li key={name}>
            <Icon size={19} />
            <div>
              <b>{name}</b>
              <small>{detail}</small>
            </div>
            <span className={status === "Registered" ? "ws-ok" : ""}>
              {status}
            </span>
          </li>
        ))}
      </ul>
      <details>
        <summary>
          System details
          <ChevronDown size={17} />
        </summary>
        <dl>
          <div>
            <dt>API server</dt>
            <dd>
              {health
                ? `v${health.version} · ${health.environment}`
                : checking
                  ? "Checking"
                  : "Offline"}
            </dd>
          </div>
          <div>
            <dt>Database</dt>
            <dd>
              {checks?.database === "connected"
                ? `Connected (${formatLatency(checks.database_latency_ms)})`
                : checking
                  ? "Checking"
                  : "Unavailable"}
            </dd>
          </div>
          <div>
            <dt>Model registry</dt>
            <dd>{checks?.model_registry ?? "Unknown"}</dd>
          </div>
          <div>
            <dt>Inference check</dt>
            <dd>{inference ?? "Unknown"}</dd>
          </div>
        </dl>
        <p>
          Registration lists configured models. Each report shows which checks
          actually ran.
        </p>
        <div className="ws-support">
          <span>
            <ScanText size={16} />
            OCR extraction
          </span>
          <span>
            <Globe2 size={16} />
            Geolocation
          </span>
          <span>
            <Layers size={16} />
            Score fusion
          </span>
        </div>
        {lastCheckedAt && (
          <small>Last checked {formatTimestamp(lastCheckedAt)}</small>
        )}
      </details>
    </section>
  );
}
