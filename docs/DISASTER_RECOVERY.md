# Disaster recovery

## Local recovery drill on 13 December 2026

A disposable PostgreSQL 16.16 database was migrated to `20261207_0006` and populated
with synthetic accounts, two workspaces, an owned analysis and a matching ELA image.
The drill used `pg_dump -Fc` and `pg_restore -e` into a fresh database and copied
the media tree to a separate directory. The restored API read the expected row and
returned the exact image bytes to the owning account. Anonymous access returned 401
and the unrelated workspace received 404. The database was connected while model
readiness remained degraded with the current unapproved registry.

For a deployment, pause writes and ingestion during the paired snapshot or use
coordinated point-in-time backups. Encrypt both backups, restrict access and set an
expiry. Restore into an isolated network with outbound providers disabled. Check
migration revision, ownership, deletion history, media hashes, worker state and
inference before switching traffic. Revoke restored sessions and reconcile deletions
made after the snapshot. Measure recovery time and the age of the last restored write.
The local drill does not establish either production target.

## Earlier rehearsal

Back up PostgreSQL and the associated media objects with a matching release and model
manifest. Record revision, backup timestamp, row and object counts, storage retention
and operator ownership. Store secrets through the provider's secret store.

For a rehearsal, use a separate empty target database, independent credentials and a fresh
media root. Generate a PostgreSQL custom-format dump with `pg_dump --format=custom`,
restore with `pg_restore --exit-on-error` to that empty target, and copy the corresponding
media snapshot. Compare Alembic revision, row and object counts and asset checksums.
Restart staging pointed at the restored copies and exercise a history read, a cited result,
ELA retrieval and a new authorized write. Record elapsed time, missing writes
and any differences. Perform restores with the command versions in
[database setup](DATABASE_SETUP.md).

The isolated PostgreSQL 16 drill restored two upload metadata records and the expected
schema revision in about 2.1 seconds for the database dump, restore and validation.
It used a scratch database and had no stored media bundle. Production recovery time
and recovery point remain unmeasured. When reversing
the video duration migration, rows above 60 seconds must be handled before the old
constraint can be restored. Prefer compatible application rollback and planned forward
schema recovery while preserving data.
