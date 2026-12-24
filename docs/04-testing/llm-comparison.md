# LLM comparison (M2 step 4, ADR-0004)

Run on 2026-12-24 with `python -m launch_radar.compare` (output folder `compare-20261224T132918Z`, kept
only in `data/eval/` and purged after 30 days). This page holds numbers and paraphrased findings
only: no transcript text, titles or quotes are copied here (NFR-07).

## What was tested

- **Sample:** piece 1 (up to 1,200 words) of 10 videos: 5 English and 5 Hindi, the two products in
  turn (iPhone 17 and Mahindra XUV 3XO), most-viewed first. 3 have manual captions, 7 auto captions.
- **Candidates:** 6 combinations of provider, model, prompt version and thinking level.
- **Gates (fixed before the run):** valid form on at least 9 of 10 pieces, fake ratio at most 15%,
  no skipped pieces.
- **Ranking rules (fixed before the run):** 1. Hindi check by eye, 2. fake ratio, 3. thoroughness,
  4. speed and free headroom. Main = top candidate; backup = best candidate from the other company.

*Fake ratio* = share of evidence quotes not found in the source text. The fact-checker
(`check_evidence`) drops those items, so a fake quote costs a lost finding, not a wrong one.

| # | Video | Product | Language | Captions | Words | Pieces |
|---|---|---|---|---|---|---|
| 1 | 4zb-7qJu9Pk | XUV 3XO | en | auto | 1247 | 1 |
| 2 | rng_yUSwrgU | iPhone 17 | en | auto | 2042 | 2 |
| 3 | ubLVIn2Q4pQ | XUV 3XO | en | auto | 2815 | 3 |
| 4 | hc8pWLBgt5Y | iPhone 17 | en | manual | 2686 | 3 |
| 5 | SnrcDjItS8s | XUV 3XO | en | manual | 2947 | 3 |
| 6 | sOK5gF3xrgI | XUV 3XO | hi | manual | 3152 | 3 |
| 7 | CQRH7UdArkc | iPhone 17 | hi | auto | 3114 | 3 |
| 8 | B0t8euFW1f8 | XUV 3XO | hi | auto | 3079 | 3 |
| 9 | VA0ReGkygFk | iPhone 17 | hi | auto | 2891 | 3 |
| 10 | YfetmXbyZzM | XUV 3XO | hi | auto | 4013 | 4 |

## Results

| Candidate | Model | Prompt | Thinking | Gates | First try | Fake (all / en / hi) | Aspects | Claims | Tokens in / out | Seconds per piece | Total time | Slow-downs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| groq-120b-v1 | gpt-oss-120b | v1 | default | pass | 6/10 | 10% / 12% / 8% | 10.0 | 9.3 | 5069 / 3109 | 4.4 | 496 s | 22 |
| groq-120b-v2 | gpt-oss-120b | v2 | default | pass | 9/10 | 9% / 3% / 14% | 9.8 | 7.4 | 3209 / 2602 | 3.8 | 403 s | 15 |
| gemini-lite-v1 | gemini-3.5-flash-lite | v1 | default | pass | 6/10 | 12% / 0% / 24% | 7.0 | 3.7 | 5040 / 2038 | 7.6 | 89 s | 0 |
| gemini-lite-v2 | gemini-3.5-flash-lite | v2 | default | pass | 8/10 | 8% / 5% / 11% | 7.4 | 4.6 | 3803 / 898 | 4.0 | 61 s | 0 |
| **gemini-lite-v2-low** | gemini-3.5-flash-lite | v2 | low | pass | 7/10 | **2% / 4% / 0%** | 6.5 | 3.2 | 3717 / 841 | 3.7 | **57 s** | 0 |
| groq-20b-v2 | gpt-oss-20b | v2 | default | **FAIL** (8/10 valid) | 3/10 | 4% / 6% / 4% | 6.25 | 2.5 | 2967 / 2000 | 6.2 | 721 s | 30 |

Aspects and claims are averages per piece. "Slow-downs" are rate-limit (HTTP 429) answers that were
waited out. Gemini returned a few temporary "high demand" errors (1 to 2 per candidate); all were
retried successfully. Every candidate gave the same overall verdict on every piece (100% agreement),
and none reported a red flag. Topic-name overlap between candidates was only 20% to 51%, mostly
wording ("heat" vs "heating"); merging names is ADR-0006's job, not the extractor's.

### What prompt v2 changed

- Right first time: Groq 6 → 9, Gemini 6 → 8 out of 10. Input tokens dropped by about 35% (fewer re-asks).
- Groq English fake ratio 12% → 3%; Gemini Hindi fake ratio 24% → 11% (0% with thinking "low").
  With v1, Gemini re-spelled one Hindi transcript, so none of its quotes on that piece matched.
- Groq Hindi fake ratio got worse (8% → 14%): it still rewrites or joins Hindi sentences instead of
  copying them.
- Claims, aspect names and red-flag text now come back in English for all candidates.

### Hindi check by eye (pieces 6 to 10, the three finalists)

Done by Claude at the user's request, so it is an AI judging AIs. The human check is the M3
evaluation set (test plan §7.4).

| # | Best | Notes (paraphrased) |
|---|---|---|
| 6 | Tie: groq-120b-v2 / gemini-lite-v2 | All quotes real for all three. gemini-lite-v2-low missed the mileage figure. |
| 7 | gemini-lite-v2-low | groq-120b-v2: 9 of 12 quotes rewritten (dropped by the fact-checker) and price marked positive where the speaker was pointing at cheaper competition. gemini-lite-v2-low: all 9 real, covered network, heating and repair cost. |
| 8 | groq-120b-v2 | 21 of 21 real and the most complete. gemini-lite-v2 translated one English phrase into Hindi inside a quote. gemini-lite-v2-low correct but thinner. |
| 9 | groq-120b-v2 | 16 of 18 real, 10 topics. gemini-lite-v2-low correct but only 3 topics; gemini-lite-v2 again quoted several sentences at once. |
| 10 | Tie | All good. The captions misheard the ground clearance (a 4-digit number for a 3-digit one); Groq repeated the caption number as a fact, Gemini wrote the sensible value. |

No candidate got an overall sentiment wrong, invented a feature, or made a claim about a different
product on these pieces.

## Decision

Rule 1 (Hindi check) was not decisive: Groq 2 wins, Gemini-low 1, two ties. Rule 2 (fake ratio)
decides it: gemini-lite-v2-low has 2% overall and 0% on Hindi, against 9% and 14% for groq-120b-v2.
Rule 4 points the same way: Gemini is about 7× faster and allows 500 requests a day against Groq's
100, and a single 50-video run needs roughly 100 to 150 calls.

- **Main:** `gemini-lite-v2-low`: Gemini 3.5 Flash-Lite, prompt v2, thinking level "low".
- **Backup:** `groq-120b-v2`: Groq `openai/gpt-oss-120b`, prompt v2. The most thorough candidate, so
  it covers the main one's weak spot.
- **Dropped:** `groq-20b-v2` (failed the gates: empty answers, most re-asks, slowest).

### Known weaknesses and follow-ups

- The main candidate finds fewer topics (6.5 vs 9.8 per piece, 5.2 on Hindi). A prompt v3 may ask for
  more topics; it must be re-compared before it replaces v2.
- Gemini sometimes still quotes several sentences at once, against the v2 rule.
- Only 10 pieces, piece 1 of each video, transcripts only. The 50-comment test moves to M3, where the
  evaluation set exists.
- The decision is **provisional until the M3 accuracy test** (NFR-10: ≥ 80% overall, ≥ 70% Hindi).

## How to repeat

```
python -m launch_radar.compare                    # all candidates
python -m launch_radar.compare --candidates gemini-lite-v2-low,groq-120b-v2
```

It spends free Groq and Gemini calls (about 15 minutes for all six) and writes `summary.md`,
`side_by_side.md` and `results.json` to `data/eval/compare-<time>/`. Only `summary.md` numbers may be
copied into `docs/`.
