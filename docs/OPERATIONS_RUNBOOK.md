# Operations runbook

Check the API liveness route for process availability and the readiness route for database
connectivity, registry metadata and the release inference check. In staging and production,
HTTP 503 with `checks.inference=unavailable` blocks traffic. Check the release preflight,
artifact hashes and startup logs, then restart once the cause is resolved. Use a staged
synthetic investigation to check OCR and live evidence flow separately. Correlate support incidents with `X-Request-ID` and structured
logs. Restrict log access and avoid using customer claims in operator probes.

| Symptom | Check and response |
| --- | --- |
| Liveness fails | Inspect process exits, memory, recent deployment and restart count. Preserve logs and roll back the application build if a change caused the fault. |
| Readiness degrades | Check DB connection and manifest readability. Verify Alembic head and model artifact integrity before admitting traffic. |
| Verification times out | Inspect provider error counts and model warmup. Record the timed-out request as inconclusive. Confirm worker pressure falls before reissuing a request because an underlying synchronous call can outlive its deadline. |
| Report or artifact missing | Verify database lookup and media volume for the same deployment. Restore media and DB from a compatible snapshot. |
| Feed data is stale | Open Intelligence and check the source's last successful poll and recent error. Verify the worker is running and uses the API's database. Check backoff and the recent `ingestion_runs` outcome before retrying. |

## Feed worker

Use the same PostgreSQL database and configuration as the API. From the
`backend` directory after activating the application environment, run
`python -m alembic upgrade head` against a reviewed staging or local database.
Supervise `python -m app.workers.ingest_feeds` as a separate process. Use
`--once` to process one due source during a local or staging check. The worker
resumes scheduling from the database after restart and reclaims expired leases.

Register a permitted RSS or Atom endpoint in Intelligence and record its usage
conditions. Check for a successful poll and inspect the event's source links and
timeline. Create a watch before polling new material if the pilot also needs to
verify alert creation. The PostgreSQL backup contains feed configuration, the
event history and alerts. Preserve the configured media directory alongside the
database backup for on-demand investigations.

Recommended operational metrics for staging are request and inference latency, stage
failures, status codes, DB pool pressure, provider failures, source freshness, queue delay,
media storage utilization, and alert delivery. Measure the [pilot targets](IMPLEMENTATION_PLAN.md)
before assigning alert thresholds and customer SLOs.
