import assert from "node:assert/strict";
import test from "node:test";
import { buildRoutes } from "./netlify-proxy.mjs";

const env = { BACKEND_ORIGIN: "https://api.example.org/" };
test("proxy authenticated endpoints before the SPA fallback", async () => {
  const rules = await buildRoutes(env, async (url) => {
    assert.equal(url, "https://api.example.org/api/v1/health/ready");
    return Response.json({
      status: "ready",
      checks: {
        database: "connected",
        model_registry: "loaded",
        inference: "ready",
      },
    });
  });
  assert.deepEqual(rules.trim().split("\n"), [
    "/api/* https://api.example.org/api/:splat 200!",
    "/media/* https://api.example.org/media/:splat 200!",
    "/* /index.html 200",
  ]);
});

test("refuse missing, insecure, recursive, offline and SPA targets", async () => {
  for (const value of [
    undefined,
    "http://api.example.org",
    "https://x:y@example.org",
    "https://example.org/api",
  ]) {
    await assert.rejects(
      buildRoutes({ BACKEND_ORIGIN: value }),
      /BACKEND_ORIGIN/,
    );
  }
  await assert.rejects(
    buildRoutes({ ...env, URL: env.BACKEND_ORIGIN }),
    /itself/,
  );
  await assert.rejects(
    buildRoutes(env, async () => new Response("<html>")),
    /JSON/,
  );
  await assert.rejects(
    buildRoutes(env, async () => Response.json({ status: "degraded" })),
    /unavailable/,
  );
});
