# ADR-0006: Automatic aspect discovery
**Status:** Accepted on 2026-12-30 (M3, FR-15). Was Proposed `[DRAFT]` (follows your Q5 choice).

**Decision:** Two passes.
- **Pass 1** extracts free-form aspects per video or comment batch (M2 `extract`, M3 `comments`).
- **Pass 2** (`launch-radar topics "<product>"`, module `topics`) merges synonyms into 6 to 10 standard aspects for the product and stores the mapping.

How pass 2 works:
- **Only names go to the LLM.** It receives every free-form name with its use count, never comment text or titles. One call per product, prompt `t1`.
- **The answer is checked in code.**
  - Small slips are fixed and noted: a forgotten name goes to `other`, an invented name is dropped, a name placed twice keeps its first place, and a topic the LLM calls "other" joins the `other` list.
  - Real problems are sent back to the LLM, up to 3 times (FR-13): a repeated topic, too few or too many topics, or many forgotten names.
  - With fewer than 10 different names, fewer than 6 topics are allowed.
- **The mapping is saved in the database** (`topic_map`; a JSON file until M4, see ADR-0003) and can be corrected with `launch-radar topics "<product>" --move NAME TOPIC`. A name or topic that does not exist is refused and nothing changes. Extractions are never rewritten: the mapping is applied when data is read, so correcting it needs no LLM call. The next report writes new cards only for topics whose comments changed.
- **Names stay stable.** A later run sends only names the mapping does not know yet, and the LLM must place them in the existing topics or in `other`. Standard names therefore stay the same from week to week, which trends and spike alerts (FR-17) depend on. `--fresh` regroups everything when the topics no longer fit.
- **Providers:** main is Gemini Flash-Lite with thinking `high` for this one call. Backup is Groq `gpt-oss-120b` with reasoning `low`. No embeddings: the LLM alone handles about 100 names in one call.

**Evidence (real run, XUV 3XO, 2026-12-30):** 111 different names (253 uses) from 3 videos and 287 comments.

| Setting | Runs | Mileage its own topic | Build quality its own topic | Names forgotten |
|---|---|---|---|---|
| Gemini, thinking low | 3 (1 with an earlier draft of `t1`) | 1 of 3 | 0 of 3 | 0 to 2 per run |
| Gemini, thinking high | 3 | 3 of 3 | 2 of 3 | 0 |
| Groq, reasoning low | 1 | no | no | 0 after 2 re-asks; 23 names in `other` |

Groq with its default reasoning returned empty answers 4 times. Groupings differ between runs even with thinking high, which is why the mapping is stored once and reviewed instead of being redone on every run.

**Alternatives:** A fixed aspect list per product type: more consistent, but not generic. Regrouping from scratch on every run: simpler, but topic names would drift and break trends.

**Consequences:**
- (+) Works for phones, cars and anything else.
- (−) Groupings vary between runs and are sometimes debatable (for example "ac" under features). The mapping is therefore stored, printed for review and can be corrected with `--move`.
- (−) New names can only join existing topics until `--fresh` is used. The command suggests this when there are more new names than known ones.
