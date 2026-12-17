# sentilliQ release review

**13 December 2026 · Hold public launch and customer pilots**

## Follow-up after local fixes

The findings below describe the initial review. The updated working tree passed 267 Python
tests, 52 frontend tests, two Netlify routing tests, the production UI build and lint checks.
The timeout test exceeded its elapsed limit by 2 ms during an intermediate run with concurrent
checks. After moving ORM configuration to startup and caching absent optional models, the
final suite passed with the original time limits. Capacity under load remains unmeasured.
Local vision inference and Urdu translation ran with their real weights. The
[paired database and media recovery drill](DISASTER_RECOVERY.md) also passed.

The deployment configuration now includes same-origin routing, an isolated API port,
an HTTPS frontend, corrected worker startup and artifact checks. Docker runtime validation
and a public browser session remain outstanding. No backend was deployed. The release
preflight correctly refuses the current credibility and face detector entries. Media
bias remains optional and disabled without review. See the
[deployment guide](DEPLOYMENT_GUIDE.md) for remaining steps.

## Original review

The published site cannot reach its API through the configured route. A production-mode text submission also returned an incomplete analysis. Use synthetic, non-sensitive examples for supervised local demonstrations until the launch checks below pass.

## Findings in priority order

### 1. Connect the published app and test a browser session

The [published homepage](https://sentilliq.netlify.app/) loaded. Its deployed JavaScript bundle `index-B8husvRe.js` selected the default `/api/v1` base. A public GET to [the readiness URL](https://sentilliq.netlify.app/api/v1/health/ready) returned HTTP 200 with `text/html` and the same SHA-256 as the homepage. The [HTTP client](../frontend/src/services/http.ts) maps this response to an unavailable service. This establishes a routing failure at that URL. A separately hosted backend could still be running.

Put `/api/*` and `/media/*` behind an HTTPS reverse proxy on the application origin, ahead of the [Netlify fallback](../frontend/netlify.toml). Pointing the browser straight from netlify.app to onrender.com would introduce a second problem. The [session cookie](../backend/app/dependencies/access.py) uses `Secure` and `SameSite=Lax`. [Browser cookie rules](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Set-Cookie#attributes) exclude cross-site API calls from that cookie's scope. Verify login, reload, analyze, view history and media, delete, and logout in a real browser. Production self-registration defaults to off. Document how an operator provisions the first account. The [container exclusions](../.dockerignore) omit the account creation script.

### 2. Restore the promised analysis features and check actual inference

The [registry](../model_artifacts/registry.yaml) marks credibility and media bias as unapproved for commercial use. [Production and staging](../backend/app/dependencies/services.py) activate the [classifier approval check](../ai/nlp/inference/service.py). In the isolated production-mode run, the readiness endpoint reported 10 registered roles and HTTP 200. An authenticated text submission returned HTTP 200 with `partial`, NLP status `unavailable_model`, no NLP verdict, and `commercial_use_unverified` warnings for both roles. The user-facing reason also exposed an absolute server path and described the registered model as missing.

Use approved replacements or explicitly exclude these features from the launch scope. Keep approval checks enabled. Review the additional unapproved registry entries for face detection, embedding and Urdu translation before enabling those features commercially. The flags record project decisions and do not establish legal rights. Require a successful synthetic inference for every advertised capability before routing traffic. The [readiness implementation](../backend/app/services/health_service.py) checks database connectivity and registry readability only. [Render](../render.yaml) checks process liveness.

### 3. Make a clean deployment reproducible

The [Docker build context](../.dockerignore) excludes weights. The [Docker startup command](../docker/backend.Dockerfile) and [Render](../render.yaml) run `fetch_models.py` before migrations. For the registered EfficientNet classifiers, the [fetch dispatcher](../ai/base/fetch.py) still calls the [ViT and DINOv2 baseline downloaders](../ai/vision/models/download.py) and then checks the results against the EfficientNet hashes. This mismatch is expected to stop fresh startup. It was established by code inspection. Docker was unavailable.

Publish the exact approved artifacts, pin each source to its matching hash, and exercise a cold build with empty caches. Keep checksum enforcement. Assemble a release commit that includes all required files. The audited tree differs from `0201f68` and the modified [orchestrator](../backend/app/services/analysis_orchestrator.py) imports an untracked `ai/nlp/inference/urdu_translator.py`. Local test results do not certify the existing commit.

### 4. Correct the worker and ingress configuration

The [production stack](../docker-compose.prod.yml) launches the worker from `/app` with only `/app` on `PYTHONPATH`. Sources are in `/app/backend/app`, copied after the package installation step. A local import check with the equivalent root-only search path failed with `No module named 'app'`. Running from `backend` with the repository root available worked. Set the worker working directory to `/app/backend` or install the complete package. Run after migrations and verify ingestion, restart, alert delivery and freshness. The Render blueprint has no separate feed worker.

Compose also publishes the API port while trusting forwarded headers from any peer. Limit direct access to the reverse proxy, restrict which peers are trusted and terminate HTTPS. See [FastAPI's proxy guidance](https://fastapi.tiangolo.com/advanced/behind-a-proxy/). Verify that media survives a redeploy. The Render blueprint sets a local directory without specifying a durable media volume.

### 5. Establish what happens to customer material

The [orchestrator](../backend/app/services/analysis_orchestrator.py) can use submitted text, extracted article text, captions and OCR or transcript content for verification. [Live search defaults](../backend/app/core/config.py) allow [external queries](../backend/app/services/verification_service.py). The [service wiring](../backend/app/dependencies/services.py) gates Wikipedia and open news with `VERIFICATION_ALLOW_LIVE`, while Google Fact Check, ClaimBuster and NewsAPI have independent flags and credentials. Check every provider before promising offline processing. No real customer submissions were used in this review.

Explain external processing before submission, identify what is stored and for how long, and test deletion and recovery with synthetic data. Validate the offline setting with outbound requests recorded in staging. Rehearse a populated restore of PostgreSQL **and** media. An empty rollback does not establish recoverability. The workspace and feed migrations deliberately refuse certain downgrades once data exists.

## Evidence from this review

| Check | Result |
| --- | --- |
| Scope | Current working files on Windows, based on `0201f68`. Tests used isolated copies without the project's private environment file, customer storage or raw datasets. |
| Backend | Python 3.12.10. Dependency consistency and Ruff formatting and lint passed. Ruff checked 312 Python files. The full pytest run had 257 passes, one failure and two skips. The two skipped tests passed with local vision and Urdu files supplied separately. |
| Frontend | Node 24.11.1. Clean locked installation completed. npm audit reported zero vulnerabilities. Formatting, lint and TypeScript passed. The Vite production build and all 52 Vitest tests across nine files passed. |
| PostgreSQL 16.16 | Fresh database migrated to `20261207_0006`, downgraded to `20261130_0002`, then migrated back to head. Worker exited successfully with no sources due. |
| API flow | In-process HTTPS test client, production settings, synthetic accounts, live news lookup and geocoding disabled, no bundled weights. Anonymous history returned 401. Login and report retrieval returned 200. An unrelated workspace received 404. Deletion returned 204 and a subsequent read returned 404. No data was submitted to the public deployment. |
| Model artifacts | All 10 locally selected primary weight files matched registry SHA-256 values. The isolated API run tested missing-weight behavior and approval checks separately. Checksums do not establish model accuracy. |

### Image timeout test

The [shared vision and OCR timeout test](../tests/integration/test_system_qa_and_security.py#L484) uses simulated slow services. It received the expected partial response and timeout codes, but recorded 364 ms of processing against a limit of 350 ms. Repeating the integration module gave 296 ms of processing and 1.263 seconds elapsed against a limit of 1.10 seconds. Running that test alone also failed at 1.219 seconds elapsed with 265 ms of reported processing. Compare service time and total time on a quiet CI runner, then measure representative uploads under expected concurrency. This synthetic test alone cannot predict customer latency.

## Release decision after fixes

Repeat the checks on one clean commit in staging, including a real browser session, representative English and Urdu cases, URL and media uploads, concurrent requests, external provider failures, backup restoration and rollback. Validate latency and accuracy against the intended use before making product claims. The existing [deepfake evaluation](../model_artifacts/vision/effnet_b0_deepfake_commercial/eval_test.md) reports 70% accuracy on 120 samples. The [credibility probe](../model_artifacts/nlp/distilroberta-base-credibility-v3-4/probe_report.md) reports four decisive correct results and three uncertain cases. These figures come from the repository. Independent field performance remains unverified.

No application or deployment settings were changed. Docker, real-browser testing, live provider quality, load capacity and recovery with populated data remain unverified. Reassess a limited pilot after these checks pass.
