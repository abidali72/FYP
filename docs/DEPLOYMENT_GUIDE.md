# Deployment and staging verification

For local development, follow the repository [README](../README.md) and
[database setup guide](DATABASE_SETUP.md). Run Alembic from `backend/` using the
environment-specific connection, then start the API and frontend. Use a freshly
migrated scratch database for smoke testing.

## Before starting a release

Use a separate PostgreSQL database, secret scope, restricted outbound network and durable
media storage. Run `python scripts/fetch_models.py --preflight --release` (or `python scripts/fetch_models.py --release`) from the repository root.
It checks commercial approval, license metadata, cold-boot delivery configuration, and SHA-256 digests before downloading models.
All four required release roles (`nlp_credibility` via `electra-small-credibility-commercial-v4`, `vision_face_detector` via `mediapipe-face-detector`, `vision_deepfake`, and `vision_manipulation`) now have verified commercial licenses (see [RIGHTS_REVIEW.md](RIGHTS_REVIEW.md)). Optional roles (`verification_embedder`, `urdu_translator`, and `nlp_media_bias`) remain `commercial_use_approved: false` pending counsel sign-off and are skipped in `release_mode`.
Document the actual rights review for each model and training dataset. Replace restricted
models and their cards, tokenizer, evaluation and weights together. Do not change an approval
flag solely to pass startup.

Publish the custom trained artifacts (`nlp_credibility`, `vision_deepfake`, and `vision_manipulation`) to private or public Hugging Face repositories via `HF_TOKEN=... python scripts/publish_models_hf.py` (or signed HTTPS archives), then configure the matching environment variables below so `--preflight --release` reports both `release_ready: true` and `cold_boot_ready: true`.

| Role | Artifact delivery |
| --- | --- |
| Credibility | `NLP_MODEL_HF_REPO` / `NLP_CREDIBILITY_HF_REPO` (optional `HF_TOKEN`), or `NLP_MODEL_WEIGHTS_URL` / `NLP_CREDIBILITY_WEIGHTS_URL` |
| Deepfake and manipulation | `VISION_DEEPFAKE_HF_REPO` / `VISION_MANIPULATION_HF_REPO`, or `VISION_DEEPFAKE_WEIGHTS_URL` / `VISION_MANIPULATION_WEIGHTS_URL` |
| MediaPipe face detector | Built-in Apache-2.0 source (`Heliosoph/mediapipe-face-onnx`), or `VISION_FACE_DETECTOR_HF_REPO` / `VISION_FACE_DETECTOR_WEIGHTS_URL` |
| Media bias, if approved | `NLP_MEDIA_BIAS_HF_REPO` or `NLP_MEDIA_BIAS_WEIGHTS_URL` |

Use trusted HTTPS sources. A raw checkpoint should be named `model.safetensors` and have the
matching metadata already present in its registry folder. A ZIP or tar archive can include the
whole artifact directory. Keep signed URLs in the service environment. Verify a cold start
with empty caches. Both deployment paths run migration on startup. Take a restorable backup
and move migration into a separate release task before using multiple replicas.

## Choose a deployment path

- **Single host with Compose.** Set `PUBLIC_HOST` to the DNS hostname without a scheme or
  path. Direct its DNS to the host and allow ports 80 and 443 for [Caddy HTTPS](https://caddyserver.com/docs/automatic-https).
  Set `POSTGRES_PASSWORD` to a random URL-safe secret. Set the model sources above and run
  `docker compose --env-file .env -f docker/docker-compose.prod.yml up -d --build`. Only the frontend publishes ports.
  Caddy must receive traffic directly. If the dedicated network conflicts with another network,
  change its subnet, proxy address and `FORWARDED_ALLOW_IPS` together. The worker starts after
  API readiness. Run `docker compose --env-file .env -f docker/docker-compose.prod.yml exec backend python ../scripts/create_workspace_account.py operator@example.org "Pilot"`
  with the real operator address to create the initial account interactively.
- **Render API and Netlify site.** Review hosting costs, including PostgreSQL and the persistent
  media disk. Configure the proxy allowlist with the actual trusted ingress addresses.
  Set `CORS_ORIGINS` to the exact public site origin. The Render blueprint defines the API,
  a singleton feed worker (`sentilliq-worker` running `app.workers.ingest_feeds`), and database.
  If deploying outside the Blueprint, run a single worker from `backend/` using
  `PYTHONPATH=.. python -m app.workers.ingest_feeds` against the migrated database.
  Set Netlify's base directory to `frontend` and set `BACKEND_ORIGIN` to the deployed API
  HTTPS origin without a path. The build verifies readiness and generates
  [proxy rewrites](https://docs.netlify.com/manage/routing/redirects/rewrites-proxies/)
  for API and media before the SPA fallback. Keep `VITE_API_BASE_URL=/api/v1`. Verify large
  uploads, long requests and browser sessions through the actual hosting path.

## Acceptance checks

Expect JSON from `/api/v1/health/ready` with HTTP 200 and `checks.inference=ready` in
staging and production. The service runs synthetic text, face detector and vision classifier
checks on startup. A missing or changed required weight degrades readiness until a successful
restart. Development reports `unchecked`. Test OCR, audio, optional provider quality and
latency separately. Process liveness alone does not qualify a deployment.

Verification providers and geocoding default to disabled in staging and production.
Review what may leave the workspace before setting `VERIFICATION_ALLOW_LIVE=true`
or `GEOCODER_ALLOW_LIVE=true`. Some providers receive actual text excerpts.
URL submissions, configured feeds, browser map tiles and model downloads use separate network
paths. Define retention and backup expiry before collecting customer material.

Check health, verify public OpenAPI is disabled, issue one authorized investigation, persist and
retrieve a temporary analysis, confirm tenant isolation across two accounts, exercise
an outage, and verify boot with restored data. Record the artifact/version digests and
deployment timings. Verify a previous app build works with the migrated schema before
calling a rollback rehearsed. No cloud deployment or public exposure was performed.
