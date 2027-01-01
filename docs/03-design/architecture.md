# Part 4: Architecture

## 4.1 Components

| Component | Responsibility |
|---|---|
| **Collector** | Talks to YouTube (search, details, comments, transcripts); tracks quota; caches |
| **Preprocessor** | Cleans text, detects language, dedupes, flags sponsorship, chunks |
| **Analyzer** | Calls the LLM for structured extraction, validates JSON, retries, merges aspects |
| **Aggregator** | Computes scores and trends with pandas; no LLM |
| **Alert engine** | Applies spike and red-flag rules to new aggregates |
| **Reporter** | Builds weekly and final reports; writes the summary text from aggregates |
| **Notifier** | Sends emails (and later Slack) |
| **Scheduler** | Triggers runs by cadence; enforces the 28-day window |
| **Storage** | JSON cache first, PostgreSQL from Checkpoint 3 |
| **API** | FastAPI endpoints that serve saved results |
| **Dashboard** | React app reading the API (read-only) |

## 4.2 Data flow

```
Scheduler ──► Collector ──► raw cache/DB
                              │
                              ▼
                        Preprocessor
                              │
                              ▼
                  Analyzer (LLM, validated JSON)
                              │
                              ▼
                  Aggregator ──► Alert engine ──► Notifier (instant email)
                       │
                       ├──► Storage ──► API ──► Dashboard
                       │
                       └──► Reporter ──► Notifier (weekly email)
```

**Step by step:**
1. User creates a product (name, keywords, launch date); the window is set.
2. Scheduler starts `launch-radar run` every evening; it does only what is due (D11) and goes on where an unfinished run stopped.
3. Collector searches, fetches details, comments, and transcripts; skips what is cached.
4. Preprocessor cleans, detects language, dedupes, flags sponsorship.
5. Analyzer extracts aspects, sentiment, claims, and red flags per video and per comment batch.
6. Aggregator merges aspects and computes scores per aspect, language, sponsorship, and day.
7. Alert engine checks rules; any hit sends an immediate email.
8. Reporter builds the weekly or final report; Notifier emails it.
9. Dashboard shows the latest saved results.

## 4.3 Weakest points
1. **Transcript source:** unofficial and may break or be blocked (R1).
2. **LLM throughput:** free-tier rate limits may break the 10-minute target (R7).
3. **Aspect consistency:** automatic aspects can differ between videos (R8).

## 4.4 Scheduled versus on demand
- **Scheduled:** collection runs, analysis, alerts, weekly reports, window closing.
- **On demand:** creating a product, manual re-run, opening the dashboard.

## 4.5 Designed to swap later
| Today | Later | How we prepare |
|---|---|---|
| JSON cache | PostgreSQL | Storage interface (`save_*`/`load_*`) so callers do not change |
| YouTube only | Reddit, Amazon, Flipkart | Common `Collector` interface and a shared `ContentItem` shape |
| One LLM | Another LLM | `LLMClient` interface (ADR-0004) |
| Transcript library | Whisper | `TranscriptProvider` interface (ADR-0001) |
| Email | Slack | `Notifier` interface |
