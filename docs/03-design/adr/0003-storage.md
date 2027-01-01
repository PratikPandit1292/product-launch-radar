# ADR-0003: Storage
**Status:** Accepted (2026-12-30, M4 step 1)
**Decision:** JSON file cache for Checkpoints 0 to 2. PostgreSQL from Checkpoint 3, when the scheduler and run history arrive.
**Alternatives:** SQLite (simpler, valid for a solo demo); MongoDB; JSON files only.
**Consequences:** (+) Postgres suits history queries, uniqueness constraints, and JSONB for LLM output, and you already know it. (−) Needs setup and migrations. The storage interface keeps the change contained.

**How it is built (M4 step 1):**
- PostgreSQL 18, installed on the laptop (no Docker). The unique rule on `aspect_scores` needs version 15 or newer (`NULLS NOT DISTINCT`).
- SQLAlchemy 2 describes the tables (`src/launch_radar/db/models.py`), psycopg 3 connects, and Alembic migrations build and change them (`launch-radar db upgrade`). A test fails when the models and the migrations differ.
- The address, with its password, is `DATABASE_URL` in `.env`; it is never printed in full.
- M4 step 2 moves the commands to the database in four parts. Part 1 is `db/store.py`, which saves and loads the same records as the JSON files, and `launch-radar db import`, which copies the existing files. Part 2: `collect` saves each run to the database as well as to a run file. Part 3: `extract` and `comments` read the run from the database and save to it, and still write a JSON copy. Until part 4, topics, totals and the report read those copies.
- Two things stay in files for now: the download cache (`data/cache/`, temporary by design) and the run files, which the evaluation tools read.
