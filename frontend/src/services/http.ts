import axios, {
  AxiosError,
  AxiosHeaders,
  type InternalAxiosRequestConfig,
} from "axios";
import { getSelectedWorkspace, selectWorkspace } from "./workspaceSelection";

export const API_TIMEOUTS = {
  DEFAULT: 30_000,
  HEALTH: 10_000,
  TEXT_ANALYSIS: 270_000,
  IMAGE_ANALYSIS: 270_000,
  VIDEO_ANALYSIS: 370_000,
  URL_ANALYSIS: 270_000,
} as const;

export function resolveApiBaseUrl(rawUrl?: string): string {
  const trimmed = rawUrl?.trim();
  if (!trimmed) {
    return "/api/v1";
  }
  const normalized = trimmed.replace(/\/+$/, "");
  return normalized || "/";
}

export function resolveDefaultTimeoutMs(rawTimeout?: string): number {
  const trimmed = rawTimeout?.trim();
  if (!trimmed) {
    return API_TIMEOUTS.DEFAULT;
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return API_TIMEOUTS.DEFAULT;
  }
  return Math.trunc(parsed);
}

export function generateRequestId(): string {
  if (
    typeof globalThis.crypto !== "undefined" &&
    typeof globalThis.crypto.randomUUID === "function"
  ) {
    return globalThis.crypto.randomUUID();
  }
  const randomPart = Math.random().toString(16).slice(2, 10);
  return `req_${Date.now().toString(16)}_${randomPart}`;
}

export const API_BASE_URL = resolveApiBaseUrl(
  import.meta.env.VITE_API_BASE_URL,
);

export const httpClient = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
  timeout: resolveDefaultTimeoutMs(import.meta.env.VITE_API_TIMEOUT_MS),
  transitional: {
    clarifyTimeoutError: true,
  },
  headers: {
    Accept: "application/json",
  },
});

function isPlainJsonPayload(data: unknown): boolean {
  if (data === null || typeof data !== "object") {
    return false;
  }
  if (typeof FormData !== "undefined" && data instanceof FormData) {
    return false;
  }
  if (
    typeof URLSearchParams !== "undefined" &&
    data instanceof URLSearchParams
  ) {
    return false;
  }
  if (typeof Blob !== "undefined" && data instanceof Blob) {
    return false;
  }
  if (typeof ArrayBuffer !== "undefined" && data instanceof ArrayBuffer) {
    return false;
  }
  return true;
}

httpClient.interceptors.request.use((config: InternalAxiosRequestConfig) => {
  const headers = AxiosHeaders.from(config.headers);

  if (!headers.has("X-Request-ID")) {
    headers.set("X-Request-ID", generateRequestId());
  }
  const workspace = getSelectedWorkspace();
  if (
    workspace &&
    (config.url?.startsWith("/analyze/") || config.url?.startsWith("/analyses"))
  ) {
    headers.set("X-Workspace-ID", workspace);
  }

  if (typeof FormData !== "undefined" && config.data instanceof FormData) {
    // Allow the browser/XHR adapter to set the multipart boundary automatically.
    headers.delete("Content-Type");
  } else if (isPlainJsonPayload(config.data) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  config.headers = headers;
  return config;
});

httpClient.interceptors.response.use(
  (response) => {
    const responseType = response.config.responseType;
    if ((!responseType || responseType === "json") && response.status !== 204) {
      const contentType = String(
        response.headers?.["content-type"] ?? "",
      ).toLowerCase();
      if (
        contentType.includes("text/html") ||
        typeof response.data !== "object" ||
        response.data === null
      ) {
        return Promise.reject(
          new AxiosError(
            "Backend API returned non-JSON response (service unreachable).",
            "ERR_BAD_RESPONSE",
            response.config,
            response.request,
            {
              ...response,
              status: 503,
              statusText: "Service Unavailable",
              data: "Backend API returned non-JSON response.",
            },
          ),
        );
      }
    }
    return response;
  },
  (error: unknown) => {
    if (
      axios.isAxiosError(error) &&
      error.response?.status === 401 &&
      error.config
    ) {
      const cfg = error.config as InternalAxiosRequestConfig & {
        _retriedWithoutWorkspace?: boolean;
      };
      const headers = AxiosHeaders.from(cfg.headers);
      const isScopedAnalysisRoute =
        cfg.url?.startsWith("/analyze/") || cfg.url?.startsWith("/analyses");
      if (
        !cfg._retriedWithoutWorkspace &&
        isScopedAnalysisRoute &&
        headers.has("X-Workspace-ID")
      ) {
        selectWorkspace(null);
        headers.delete("X-Workspace-ID");
        cfg.headers = headers;
        cfg._retriedWithoutWorkspace = true;
        return httpClient.request(cfg);
      }
    }
    return Promise.reject(error);
  },
);
