# ADR-0001: Transcript source
**Status:** Proposed `[DRAFT]`
**Context:** The official captions endpoint requires authorization as the video owner. `youtube-transcript-api` works for public videos but uses an undocumented endpoint, so it can break or be blocked from cloud servers.
**Decision:** Use `youtube-transcript-api` for English and Hindi, behind a `TranscriptProvider` interface in one module. Fallback chain: other available language or auto captions, then title + description + comments only. Pin the library version.
**Alternatives:** Whisper speech-to-text on audio (needs audio download, which conflicts with YouTube's terms `[VERIFY]`, and is slow); paid transcript service (cost); comments only (loses creator opinion).
**Consequences:** (+) Free and fast. (−) May break without notice, and use of unofficial access may conflict with YouTube's terms `[VERIFY]`, so the project is positioned as a learning and portfolio project. Mitigation: isolated module, manual smoke test (`pytest -m smoke`; not in CI, because YouTube often blocks cloud servers and it would fail at random), graceful fallbacks.
