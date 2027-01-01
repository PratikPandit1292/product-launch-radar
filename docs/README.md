# Product Launch Radar: Phase 0 Documentation (v1.0, ready to commit)

**Status:** v1.0. Built from your questionnaire answers plus your answers to Q1 to Q10. Decisions D1 to D12 are adopted as defaults; change any row in section 0.3 and update the matching part.
**Tags used:** `[YOU]` = your decision or answer. `[DRAFT]` = I proposed it, you must approve or change it. `[VERIFY]` = a fact to check against the current official source before relying on it.

This one file is also split into the repo structure below (see the `docs/` folder in the zip):

```
docs/
├── 01-planning/problem-statement.md        ← Part 1
├── 02-requirements/requirements.md         ← Part 2
├── 02-requirements/user-stories.md         ← Part 3
├── 03-design/architecture.md               ← Part 4
├── 03-design/data-model.md                 ← Part 5
├── 03-design/adr/0001..0006-*.md           ← Part 6
├── 04-testing/test-plan.md                 ← Part 7
├── 05-project/risk-register.md             ← Part 8
├── 05-project/roadmap.md                   ← Part 9
└── glossary.md                             ← Part 10
```

---

## Part 0: How to review this (read first)

### 0.1 Your decisions, as recorded

| # | Topic | Your decision |
|---|---|---|
| Q1 | Primary user | Product or marketing manager |
| Q2 | What they do with the output | Spot problems early AND gauge overall launch reception |
| Q3 | Dashboard | Simple read-only dashboard is IN version 1 |
| Q4 | Language | English AND Hindi from the start |
| Q5 | Topics judged | AI discovers the main aspects automatically per product |
| Q6 | Out of v1 | Reddit, Amazon/Flipkart, user login, competitor comparison, chat with data |
| Q7 | Success goal | 50 videos plus comments in under 10 min, at least 80% correct on 100 hand-labelled comments |
| Q8 | Time available | 4 to 5 hours per day |
| Q9 | LLM budget | Free tier only |
| Q10 | Test products | Newest iPhone (main) or a newly launched car |

### 0.2 Things I changed or flagged in your original answers

1. **FR-03 fix:** `videos.list` does not return comments. Comments come from `commentThreads.list`. Fixed in FR-04.
2. **Quota fix (updated after checking the official quota page):** the default is **10,000 units per day** for most endpoints (`videos.list` and `commentThreads.list` cost 1 unit per call). `search.list` is now documented with its **own bucket of 100 calls per day**. Your original "100 per day" was right for search; it just does not use up the 10,000 units. Check the Quotas page in your own Google Cloud Console to confirm what your project gets `[VERIFY]`.
3. **Conflict resolved:** 1.6 said "no dashboard" but 2.3 said "dashboard anytime." You chose a read-only dashboard (Q3), so I removed it from "out of scope." Only **real-time** updates are out. Data refreshes on the schedule.
4. **Conflict resolved:** 1.6 said "English only," but you chose English and Hindi (Q4). English-only is removed from out of scope.
5. **Scope warning:** Hindi + dashboard + alerts + free-tier LLM together is a lot for version 1. I marked the dashboard and Hindi as **Should** (cut first if time runs short), and listed this as risk R9.
6. **FR-06 was unfinished.** I rewrote it as the email and alert requirements.
7. **Out-of-scope item 4 ("not figured out")** is now the Q6 list.

### 0.3 Decisions I made on your behalf: approve or change each

| ID | Decision `[DRAFT]` | Your verdict |
|---|---|---|
| D1 | Sentiment target measured as **accuracy ≥ 80% overall**, and **≥ 70% on Hindi/Hinglish** comments, reported alongside macro F1 | |
| D2 | Evaluation set: 100 hand-labelled comments (at least 30 in Hindi or Hinglish), plus 10 hand-labelled videos | |
| D3 | Stack: Python, FastAPI, APScheduler, PostgreSQL (from Checkpoint 3), React + TypeScript + Tailwind + Recharts | M4 (2026-12-30): Windows Task Scheduler instead of APScheduler; PostgreSQL confirmed (ADR-0003) |
| D4 | Spike alert rule: negative share of new items today is ≥ 2 standard deviations above the 7-day average, with at least 10 new items; OR any red-flag topic (fake/counterfeit, safety, defect) appears | |
| D5 | Store no commenter names or IDs (data minimization) | |
| D6 | Raw API data (titles, comment text, transcripts, metadata) is deleted or refreshed within 30 days of collection. Derived aggregates are kept beyond that only if you accept YouTube's derived-metrics amendment; otherwise they are deleted too. `[VERIFY policy]` | |
| D7 | LLM provider decided after a 1-day comparison of Groq and Gemini free tiers (ADR-0004) | Done 2026-12-24: Gemini main, Groq backup (ADR-0004) |
| D8 | Aspects found in two passes: free-form per video, then merged into 6 to 10 standard aspects per product (ADR-0006) | |
| D9 | Test coverage target: at least 70% on core logic, CI must be green to merge | |
| D10 | Single user, no login. Dashboard runs locally or behind a private link | |
| D11 | Run cadence: daily in week 1, every 2 to 3 days in weeks 2 and 3, twice in week 4, final report on day 28 | M4 (2027-01-01): collection on days 1 to 7, 9, 11, 14, 16, 18, 21, 25 and 28; reports on days 7, 14, 21 and 28. Missed days get one catch-up run (`run_calendar.py`) |
| D12 | Max 50 new videos per run, top 15 videos get comment refreshes | Was "per product" until M4: a product that reached 50 on launch day would never have got a new video (FR-06) |

---

# Part 11: Open items for you

These are the only things I cannot decide for you.

1. **Veto check on D1 to D12 (section 0.3).** They are adopted as defaults. If you disagree with any, tell me the ID and I will update the affected parts.
2. **Final test product and its launch date** (the window start). The newest iPhone's launch may already be more than 28 days old today (3 Dec 2026). If so, either pick a product launching now for live monitoring, or use the backfill plan in R10 for a demo. A newly launched car in India can give a better Hindi test than an iPhone.
3. **Email account** that sends the reports (a new Gmail with an app password is fine).
4. **Google Cloud project and YouTube API key.** Create them yourself, then check the Quotas page for your real limits.
5. **Accept (or skip) YouTube's derived-metrics amendment**, which decides whether you may keep sentiment aggregates beyond 30 days (D6).
6. **List any term you still cannot explain in your own words** so I can add it to the glossary.
