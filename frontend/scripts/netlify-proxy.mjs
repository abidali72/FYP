import { writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";

export async function buildRoutes(env, request = fetch) {
  const raw = env.BACKEND_ORIGIN?.trim();
  if (!raw || !/^https:\/\/[a-z0-9.-]+(:\d+)?\/?$/i.test(raw)) {
    throw new Error(
      "Set BACKEND_ORIGIN to the backend HTTPS origin without a path or credentials.",
    );
  }
  const { origin } = new URL(raw);
  if (
    [env.URL, env.DEPLOY_URL, env.DEPLOY_PRIME_URL].some(
      (site) => site && new URL(site).origin === origin,
    )
  )
    throw new Error("The backend cannot be the Netlify site itself.");
  const response = await request(origin + "/api/v1/health/ready", {
    redirect: "error",
    signal: AbortSignal.timeout(15000),
  });
  if (
    response.status !== 200 ||
    !response.headers.get("content-type")?.includes("application/json")
  ) {
    throw new Error("Backend readiness must return HTTP 200 and JSON.");
  }
  const result = await response.json();
  if (
    result.status !== "ready" ||
    result.checks?.database !== "connected" ||
    result.checks?.model_registry !== "loaded" ||
    result.checks?.inference !== "ready"
  ) {
    throw new Error("Backend database or inference is unavailable.");
  }
  return [
    `/api/* ${origin}/api/:splat 200!`,
    `/media/* ${origin}/media/:splat 200!`,
    "/* /index.html 200",
    "",
  ].join("\n");
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  await writeFile(
    new URL("../dist/_redirects", import.meta.url),
    await buildRoutes(process.env),
  );
}
