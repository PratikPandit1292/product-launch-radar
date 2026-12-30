# ADR-0003: Storage
**Status:** Accepted (2026-12-30, M4 step 1)
**Decision:** JSON file cache for Checkpoints 0 to 2. PostgreSQL from Checkpoint 3, when the scheduler and run history arrive.
**Alternatives:** SQLite (simpler, valid for a solo demo); MongoDB; JSON files only.
**Consequences:** (+) Postgres suits history queries, uniqueness constraints, and JSONB for LLM output, and you already know it. (−) Needs setup and migrations. The storage interface keeps the change contained.

**How it is built (M4 step 1):**
- PostgreSQL 18, installed on the laptop (no Docker). The unique rule on `aspect_scores` needs version 15 or newer (`NULLS NOT DISTINCT`).
- SQLAlchemy 2 describes the tables (`src/launch_radar/db/models.py`), psycopg 3 connects, and Alembic migrations build and change them (`launch-radar db upgrade`). A test fails when the models and the migrations differ.
- The address, with its password, is `DATABASE_URL` in `.env`; it is never printed in full.
- The commands still read and write JSON files until M4 step 2 moves them to the database.
