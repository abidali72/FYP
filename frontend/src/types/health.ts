export interface HealthStatusResponse {
  status: "ok";
  service: string;
  version: string;
  environment: string;
  timestamp?: string;
}

export type HealthResponse = HealthStatusResponse;

export interface LivenessResponse {
  status: "alive";
  service: string;
  version: string;
  timestamp: string;
}

export interface ReadinessChecks {
  database: "connected" | "unavailable";
  database_latency_ms: number | null;
  model_registry: "loaded" | "missing";
  inference?: "ready" | "unavailable" | "unchecked";
}

export interface ReadinessResponse {
  status: "ready" | "degraded";
  checks: ReadinessChecks;
  models_registered: number;
  registered_roles?: string[];
  timestamp: string;
}

export interface DatabaseHealthResponse {
  status: "connected" | "unavailable";
  latency_ms: number | null;
  detail: string | null;
  timestamp: string;
}
