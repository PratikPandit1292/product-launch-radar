# ADR-0003: Storage
**Status:** Proposed `[DRAFT]`
**Decision:** JSON file cache for Checkpoints 0 to 2. PostgreSQL from Checkpoint 3, when the scheduler and run history arrive.
**Alternatives:** SQLite (simpler, valid for a solo demo); MongoDB; JSON files only.
**Consequences:** (+) Postgres suits history queries, uniqueness constraints, and JSONB for LLM output, and you already know it. (−) Needs setup and migrations. The storage interface keeps the change contained.
