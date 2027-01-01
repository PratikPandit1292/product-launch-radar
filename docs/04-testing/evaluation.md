# Comment accuracy against the answer key (M3 step 4, NFR-10)

How often the LLM's comment sentiment matches the hand-labelled answer key (D2). Tool:
`python -m launch_radar.evaluate`. It writes `data/eval/accuracy-<time>/`: `report.md`
(numbers only, copied below), `mistakes.md` (comment text, never committed) and
`predictions.csv`.

## Method (fixed before the run)

- **Answer key:** `eval/labels/comments.csv`, 100 comments labelled by hand before any LLM saw
  them. 7 are `skip`, so **93 are scored**: 53 English, 40 Hindi (35 Hinglish, 5 Devanagari).
  The guide is `labelling-guide.md`.
- **Candidates:** main and backup from ADR-0004, each **on its own** (no failover), with comment
  prompt `c1`. Comments are sent in batches per product (50 XUV 3XO, 43 iPhone 17), with the
  product name but no video title, because the answer key mixes many videos. A real run gives
  the title as well.
- **Scores:** accuracy with a 95% range (Wilson interval), macro F1, precision and recall per
  label, and a confusion table, for all comments, English, Hindi (hi + Hinglish) and each
  product.
- **Bars (NFR-10):** at least 80% overall and 70% on Hindi. Verdict per bar: *pass* means at
  or above the bar; *borderline* means below it, but the bar is inside the range (needs more
  labels); *fail* means the whole range is below.
- **Decision rule for ADR-0004:**
  - Main passes both bars: the decision is confirmed.
  - Main fails but the backup passes: reopen the decision and propose a swap.
  - Both fail: stay provisional and try a new comment prompt (`c2`).

## Run 1: 2026-12-27, prompt c1

| Candidate | Labelled | Overall | Hindi | NFR-10 |
|---|---|---|---|---|
| main: Gemini 3.5 Flash-Lite, thinking low | 93 of 93 | 60% (50–70%) fail | 70% (55–82%) pass | not met |
| backup: Groq gpt-oss-120b | 43 of 93 | 53% (39–67%) | 63% (41–81%) | unknown (incomplete) |

**Main, by group**

| Group | Comments | Correct | Accuracy | 95% range | Macro F1 |
|---|---|---|---|---|---|
| All | 93 | 56 | 60% | 50–70% | 0.59 |
| English | 53 | 28 | 53% | 40–66% | 0.47 |
| Hindi (hi + Hinglish) | 40 | 28 | 70% | 55–82% | 0.68 |
| Hinglish | 35 | 25 | 71% | 55–84% | 0.71 |
| Hindi in Devanagari | 5 | 3 | 60% | 23–88% | 0.25 |
| Mahindra XUV 3XO | 50 | 35 | 70% | 56–81% | 0.66 |
| iPhone 17 | 43 | 21 | 49% | 35–63% | 0.48 |

**Main, confusion table** (rows: answer key, columns: AI)

| Answer key \ AI | positive | neutral | negative |
|---|---|---|---|
| positive | 18 | 14 | 2 |
| neutral | 4 | 28 | 3 |
| negative | 1 | 13 | 10 |

Per label: positive precision 78%, recall 53%; neutral 51% and 80%; negative 67% and 42%.

**Backup:** it labelled the iPhone batch (43 comments, 1 call). The XUV batch of 50 failed:
- Groq sent back an empty answer three times.
- Its fourth answer stopped after comment 6.

On the 43 comments both labelled, the two agreed 33 times. Groq's timing is not meaningful:
the computer slept during the run.

## What the numbers say

1. **The main model says "neutral" far too often.** It said neutral 55 times against 35 in the
   key. 14 of the key's positives and 13 of its negatives became neutral. Almost every
   mistake involves neutral; positive and negative are confused only 3 times.
2. **English scored lower than Hindi** (53% against 70%). That is the opposite of the risk
   expected in R5. The iPhone comments, mostly English, scored lowest (49%).
3. **Part of the gap is in the answer key, not the model.** About 20 of the main model's 37
   disagreements are comments where the answer key itself departs from `labelling-guide.md`:
   - praise for the creator or the video, which the guide says is neutral
   - questions and requests, which are neutral
   - "first like" comments, which are neutral
   - preferring a rival product, which is negative for this product

   This count is a first reading by the AI assistant, so it is **not** used to change any
   label or any number above. A blind re-check by the labeller decides it (next steps).
4. **The backup can fail on a 50-comment batch.** In real runs a failed batch is retried in
   the next run (NFR-04), but a backup that fails large batches gives little protection. A
   smaller batch for Groq is the likely fix, and it needs its own test.

## Decision

- By the rule above, the main model fails the overall bar and the backup is incomplete.
- **ADR-0004 stays provisional** and is not reopened: there is no evidence that the backup
  is better.

## Blind re-check of the answer key (method, before any re-labelling)

- **Who and what:** the labeller re-labels **all 100** comments, not only the disagreements,
  with `python -m launch_radar.recheck`:
  - in a new random order
  - without the first label or any AI answer
  - strictly by `labelling-guide.md`; its quick-check box only restates existing rules
- **What is kept:**
  - The re-checked label is used for scoring.
  - The first is kept in `first_label` (and in git history).
- **What is reported:**
  - how often the two passes agree
  - every change, by direction
  - run 1 re-scored against the new labels with the **same AI answers**, so the difference
    comes from the labels alone. Both scores are kept.
- **Limit:** prompt c2 will be tuned on these same comments, so its final check is on about
  50 freshly labelled comments.

## Blind re-check: results (2026-12-28)

**The two passes agreed on 59 of 100 comments (59%).** 41 labels changed:

| First label → re-checked | Count |
|---|---|
| positive → neutral | 16 |
| negative → neutral | 9 |
| skip → neutral | 6 |
| neutral → negative | 6 |
| positive → negative, negative → positive, neutral → positive, skip → positive | 1 each |

- **Most changes went to neutral:** 31 of the 41, and 14 of them were English comments that
  first said positive. This fits the guide's rule that praise for the video or the creator
  only is neutral.
- **The answer key now has 0 skips,** so all 100 comments have a sentiment.
- **New label mix:**
  - English: 15 positive, 36 neutral, 9 negative
  - Hinglish: 5 positive, 18 neutral, 12 negative
  - Hindi: 5 neutral

**Run 1 re-scored** (the same AI answers, only the key changed; 93 comments, because the 7
first-pass skips have no AI answer in run 1):

| Main (Gemini, c1) | First key | Re-checked key | "Always neutral" with the re-checked key |
|---|---|---|---|
| Overall | 60% (50–70%), macro F1 0.59 | **75% (66–83%), macro F1 0.72** | 57%, macro F1 0.24 |
| English (53) | 53% (40–66%), 0.47 | 75% (62–85%), 0.73 | 57% |
| Hindi (40) | 70% (55–82%), 0.68 | **75% (60–86%), 0.76** | 57% |

| Re-checked key \ AI | positive | neutral | negative |
|---|---|---|---|
| positive (19) | 16 | 2 | 1 |
| neutral (53) | 7 | 43 | 3 |
| negative (21) | 0 | 10 | 11 |

**What it means:**
1. **The overall score is borderline, and Hindi passes.**
   - Overall: 75% is under the 80% bar, but 80% is inside the range.
   - Hindi: 75% is above the 70% bar.
   - So NFR-10 is "met, but close: needs more labels".
2. **The gain is not just "more neutrals in the key".**
   - A model that always answers neutral would also gain, from 38% to 57%.
   - But macro F1, which that trick cannot fool, rose from 0.59 to 0.72. The "always
     neutral" model gets 0.24.
3. **The remaining weakness is negatives.**
   - The AI finds only 11 of 21 negative comments (recall 52%) and calls 10 of them neutral.
   - It finds 16 of 19 positives and 43 of 53 neutrals.
   - Prompt c2 should aim here.
4. **59% self-agreement is low.** Sentiment on short comments is hard even for one careful
   person, and the first pass was looser than the guide. Treat any single score as ±8–10
   points.
5. **Possible influence.** Before re-checking, the labeller knew from run 1 that the AI leans
   neutral. Three things limit this:
   - all comments were re-labelled, blind and in a new order
   - the first labels stay on record
   - the final decision uses about 50 fresh comments labelled before any AI sees them

## Run 2: prompt c1 against c2 (2026-12-29)

- **Setup:** main provider only (Gemini 3.5 Flash-Lite, thinking low), on all 100 re-checked
  comments. There are no skips now.
- **What c2 changes:** c2 is c1 plus a "Deciding the sentiment" section:
  - neutral only when there is no feeling about the product
  - criticism counts even when it is mild, polite, joking or indirect
  - signs of each label
  - 10 examples: 6 from the labelling guide and 4 invented. None is close to an answer-key
    comment; the highest text similarity is 0.51.
- **Repeats:** each prompt ran twice. One extra c1 run broke off on a network error and is not
  counted.
- **Decision rule (fixed before the runs):** c2 goes forward if, on average, overall accuracy
  and negative recall are higher, Hindi stays at 70% or more, and macro F1 is not lower.

| Average of 2 runs | c1 | c2 |
|---|---|---|
| Overall | 76.0% (75, 77) | 76.5% (76, 77) |
| English (60) | 76.0% | 77.5% |
| Hindi (40) | 76.5% (75, 78) | 75.0% (75, 75) |
| Macro F1 | 0.71 | 0.72 |
| Negative recall (21) | 52% (52, 52) | 57% (62, 52) |
| Neutral recall (59) | 85.5% | 85.5% |
| Positive recall (20) | 72.5% | 70.0% |
| Same label in both of its runs | 94 of 100 | 91 of 100 |

**Result:**
- **c2 passes all four parts of the rule, but only just.** The overall gain is half a
  comment, and the negative gain comes from one of its two runs.
- **c1 and c2 gave different labels to only 5 of 100 comments.** The extra wording barely
  changes how the model answers.
- In practice, **c1 and c2 are tied.** Both are about 76% overall (borderline for NFR-10) and
  about 76% on Hindi (pass).

**Why the prompt cannot fix the rest:**
- Every run misses about 8 of the 21 negative comments in the same way.
- By the assistant's reading, most of them are not clear complaints about this product:
  comments about another product, questions, criticism of the creator, or a passing joke.
  The guide treats those as neutral or borderline.
- The labeller agreed with themselves on 59% of the first pass. So the remaining gap looks
  like how hard the task is, more than how the AI is told to do it.
- The answer key stays frozen. More prompt rounds on these 100 comments would only fit the
  prompt to them, so there is **no c3**.

**Decision:**
- c2 goes forward under the rule. **Step 4 tests both c1 and c2** on about 50 freshly labelled
  comments, and that result decides the default prompt and ADR-0004.
- Real runs keep using c1 until then (`COMMENT_PROMPT_VERSION = "c1"`).

## Step 4: fresh check (method and rules, written before labelling)

- **Comments:** 60 new ones, from `python -m launch_radar.freshset`:
  - 30 English, 27 Hinglish, 3 Devanagari, so 30 count as Hindi
  - products taking turns, a new fixed seed
  - none from the answer key
  - labelled by hand before any AI result on them exists
- **Runs:** c1 and c2, twice each, with the main provider only:
  `python -m launch_radar.evaluate --only main --labels eval/labels/fresh_comments.csv
  --prompt c1|c2`.
- **Default prompt:** c2 replaces c1 only if, averaged over its 2 runs on the fresh comments,
  it beats c1 overall by **at least 3 points** and its Hindi score does not drop. Otherwise c1
  stays, so thousands of saved comment labels are not redone for no real gain.
- **ADR-0004,** judged with the chosen prompt on the fresh comments:
  - overall at least 80% and Hindi at least 70%: **confirmed**
  - a bar inside the range (borderline): **confirmed, flagged "close"**, with quality watched
    in later runs
  - a whole range below a bar: **stays provisional**, and the next try changes one thing at a
    time (video titles as context, or thinking "medium")
- **Information only:** the 160 comments together (answer key plus fresh) give a tighter
  range, but 100 of them were used for tuning, so that number decides nothing.
- **Limit:** 60 comments give a range of about ±12 points.

## Step 4: fresh check results (2026-12-29)

- **Labels:** 60 fresh comments, labelled by hand before any AI run on them: 35 neutral,
  16 positive, 9 negative. 30 English, 27 Hinglish, 3 Devanagari.
- **Runs:** main provider (Gemini 3.5 Flash-Lite, thinking low). Every run was complete
  (60 of 60).

| Average of 2 runs | c1 | c2 |
|---|---|---|
| Overall | **83.5%** (82, 85) | 83.0% (83, 83) |
| 95% range of each run | 70–89%, 74–92% | 72–91%, 72–91% |
| English (30) | 81.5% | 83.0% |
| Hindi (30) | **85.0%** (83, 87) | 83.0% (83, 83) |
| Macro F1 | 0.80 | 0.79 |
| Negative recall (9) | 56% (5 of 9) | 56% (5 of 9) |
| Negative precision | 100% | 100% |
| Neutral recall (35) | 95.5% | 95.5% |
| Positive recall (16) | 72% | 72% |

**Decisions, by the rules written before labelling:**

1. **The default prompt stays c1.** c2 does not beat c1 by 3 points: it is 0.5 points
   lower overall and 2 points lower on Hindi.
2. **NFR-10 is met with c1** on the fresh comments: 83.5% overall (bar 80%) and 85% on
   Hindi (bar 70%). **ADR-0004 is confirmed.** One run's range starts at 70% and the other's
   at 74%, so 60 comments cannot prove the overall score is above 80%. Quality is watched in
   later runs.

**Also noted:**

- **Information only:** all 160 comments with c1 (answer key plus fresh). Overall is about
  77–80% across the two runs, and Hindi about 79–81%. 100 of these were used for tuning, so
  this decides nothing.
- **Why the fresh comments score higher than the answer key:** the fresh set has fewer
  borderline comments. The answer key held the hardest ones, and those were re-labelled once.
  Both sets are small, so neither number is exact.
- **Known weakness: complaints are under-counted.**
  - Every run, with both prompts, found only 5 of the 9 negative comments. The other 4 were
    called neutral.
  - When the AI does say negative, it is always right (precision 100%).
  - So reports will show a **lower share of negative comments** than people really wrote,
    and red-flag alerts should not rely on the comment sentiment alone. This is recorded
    in R5.
  - Later ideas, one at a time: video titles as context, or thinking "medium".

## Step 5: the backup for comments (2026-12-29)

**Cause of run 1's failed Groq batch:** gpt-oss "thinks" before answering, and the thinking
counts against Groq's answer limit.
- On a 50-comment batch with default thinking, the answer stopped at 3,072 tokens. 2,875 of
  them were thinking, so only 8 of 50 items were written (`finish_reason: length`).
- With `reasoning_effort: low`, the same batch used 765 thinking tokens and 4,108 tokens in
  total, and all 50 items came back in 3.2 s.
- Allowing a longer answer also worked, but it used 6,355 tokens, close to the free limit of
  8,000 tokens a minute.

**Change:**
- Comments now use Groq with `reasoning_effort: low` (`COMMENT_BACKUP`). Transcripts keep the
  M2 setting.
- Groq answers reported as cut off are refused at once, with the token counts, instead of
  being asked again.

**Decision rule (fixed before the runs):** the backup is fit for comments if it labels every
comment in all 4 runs. If it scores under 70% overall on the fresh comments, ADR-0004 and R7
get a note that comments it labels are lower quality.

| Groq gpt-oss-120b, reasoning low, prompt c1 | Answer key (100) | Fresh (60) |
|---|---|---|
| Comments labelled | 100 and 100 of 100 | 60 and 60 of 60 |
| Overall | 75.5% (75, 76) | **81.5%** (85, 78) |
| Hindi | 76.5% (78, 75) | **83.5%** (87, 80) |
| Macro F1 | 0.71 | 0.78 |
| Negative recall | 55% | 72% (7 and 6 of 9) |
| Main (Gemini, c1), for comparison | 76.0% overall, 76.5% Hindi | 83.5% overall, 85.0% Hindi |

**Result:**
- **Fit for comments.** Every batch completed. Groq's limit of 8,000 tokens a minute caused
  one short wait, which the normal retry handled.
- Accuracy is **close to the main model's** and well above 70%, so no lower-quality note is
  needed.
- Groq varies more between runs (85% against 78% on the fresh comments), but on the fresh
  set it found more of the negatives.

## Topic cards: summary check (2026-12-30)

**What:** the first report (`launch-radar report`, FR-23) on Mahindra XUV 3XO: 2,420
labelled comments and 30 analysed reviews, 10 standard topics, one card each (prompt s1,
Gemini Flash-Lite, thinking low).

**Run:** 10 cards in about 2 minutes, 16 calls. 6 cards were sent back once because the
summary guessed how many people said something ("many", "a few"); all came back clean on
the second try.

**Faithfulness check (by hand):** 2 points from each card (20 points), each read against
every comment and review quote it cites.

| Check | Result |
|---|---|
| Points supported by their cited sources | 20 of 20 |
| Citations that really say the point | 80 of 82 (98%) |
| Points placed under a neighbouring topic | 2 (mileage complaints in the performance and engine cards, because those comments name both topics) |

The 2 wrong citations were a comment about another car's mileage, and a positive remark
under a complaint. Neither is shown as a quote: under a complaint, code shows quotes whose
own label is negative first. Before that rule, the first quote under "low city mileage" was
the other car's comment, cut off before its relevant part; quotes are now also preferred
short enough to show whole.

**Limits:** one card's points still used "frequently", which the counting-word check does
not catch; the check is kept narrow, so a superlative such as "the most powerful engine"
is not sent back. Each card reads at most 120 comments (most-liked, balanced by sentiment)
within a character budget, and says so.

**Second product (iPhone 17, 2026-12-30):** 3,523 comments and 27 reviews, 10 cards (one
moved to the Groq backup when Gemini was busy). Check by hand: the first complaint of each
card (9 points; storage had none) against every source it cites. 8 of 9 points fully
supported and 1 partly; 49 of 53 citations (92%) say the point. The partly supported point
("base camera not as good") cited a comment about the iPhone 17 Air: 6% of iPhone comments
are about related models (R11). The 4 weak citations are 1 other-model comment and 3
positive or question comments under a complaint. Those 3 are never shown as quotes,
because code shows a complaint's negative quotes first; the other-model comment is shown.

## Video scoring: baseline (2026-12-30)

**Question:** does the LLM read a whole review the way a person does? The reviewer numbers
in the report (FR-16) come only from video extractions, so this checks them.

**Answer key:** the 10 comparison videos (6 XUV 3XO, 4 iPhone 17; 5 English, 5 Hindi),
labelled feature by feature (`labelling-guide.md`): 223 features, each with a standard topic
and positive / average (`neutral`) / negative. Every video's overall verdict is positive.

**Method (no LLM call):** `python -m launch_radar.videoscore` reads the saved extractions
(transcript prompt v2, Gemini Flash-Lite). Per video, both sides become a set of
*opinions*, one (standard topic, sentiment) pair each, such as "mileage negative". The LLM's
aspect names go through the product's topics file, so words never have to match. `other`
is left out on both sides (8 features). The 3 iPhone videos not extracted before were
extracted for this, and the iPhone topics file was made (`launch-radar topics`); one hand
fix there moved "colours" from display to design.

| Group | Videos | Topics found | Topics right | Opinions found (recall) | Opinions right (precision) | F1 |
|---|---|---|---|---|---|---|
| All | 10 | 79% (69/87, 70–86%) | 95% (69/73, 87–98%) | 59% (79/135, 50–66%) | 90% (79/88, 82–95%) | 71% |
| English | 5 | 81% (35/43) | 92% (35/38) | 61% (40/66, 49–71%) | 83% (40/48, 70–91%) | 70% |
| Hindi | 5 | 77% (34/44) | 97% (34/35) | 57% (39/69, 45–68%) | 98% (39/40, 87–100%) | 72% |
| XUV 3XO | 6 | 73% (37/51) | 92% (37/40) | 55% (42/77, 43–65%) | 84% (42/50, 71–92%) | 66% |
| iPhone 17 | 4 | 89% (32/36) | 97% (32/33) | 64% (37/58, 51–75%) | 97% (37/38, 87–100%) | 77% |

| Sentiment | Found (recall) | Right (precision) |
|---|---|---|
| positive | 82% (63/77, 72–89%) | 94% (63/67, 86–98%) |
| average (neutral) | 10% (4/39, 4–24%) | 100% (4/4) |
| negative | 63% (12/19, 41–81%) | 71% (12/17, 47–87%) |

Overall label: 10 of 10, which says little because every video is positive.

**What the numbers say:**
- **What it says is right (90%), but it says less than a person.** It finds 4 in 5 of the
  topics a reviewer covers, and 59% of the opinions. Hindi is no worse than English.
- **It almost never says "average".** Of 56 missed opinions, 33 are on a topic the LLM did
  mention, but with another sentiment, mostly positive where the person wrote average
  ("design same as last year", "boot space okay for the size"). The extraction form keeps
  one sentiment per aspect name, so a mixed topic tends to come out as its main tone.
- **Complaints: 63% found** (12 of 19), close to the comments' negative recall. Missed ones
  include city mileage (10–13 km/l against 20.1 claimed), no diesel automatic, and the
  three-cylinder petrol: short remarks inside long, positive reviews.
- **Some "extras" are gaps in the answer key, not LLM mistakes.** Video 1 (the shortest
  hand list) has 4 of the 9 extras, such as seats "a bit too snug" and a small boot, which
  the reviewer does say.
- Opinions in one video are not independent, so the ranges are a rough guide; 10 videos is a
  small sample.

**Decision:** baseline only, no pass bar yet. The reviewer side of the report can be trusted
for *what* is said (precision 90%) but undercounts average and some negative points. Ideas
for later, one at a time and measured with this same answer key: let the form hold two
sentiments for one aspect (or a "mixed" note), and a prompt rule to list every drawback,
even a small one.

## Measuring again after the 30-day deletion (M4)

The answer keys keep IDs and labels only. Their texts are deleted with the run files 30 days
after fetching (NFR-07), so fetch them again before any new measurement:

```
python -m launch_radar.refresh      # about 6 YouTube quota units, no LLM call
python -m launch_radar.evaluate     # finds the refreshed texts by itself (so does recheck)
launch-radar extract "<product>" --run <file printed by refresh> --redo   # before videoscore
```

It writes one file per product in `data/eval/refresh/`, with the comments of `comments.csv`
and `fresh_comments.csv` and the transcripts of the videos in `videos.csv`. The files are
deleted after 30 days too, the next time `refresh`, `evaluate` or `recheck make` runs.

Read the numbers it prints before trusting a new score:

- **No longer on YouTube:** the comment was deleted or hidden. It is not scored, so the
  sample is smaller than in the runs above.
- **Changed text / maybe edited:** the comment was edited after it was labelled, so its label
  is doubtful. The changed text is still scored. The IDs are in the file under `refresh`;
  with more than a few, re-check those labels first. "Changed" needs the old run file, so it
  only works within 30 days of labelling. After that the date of the last edit is used
  ("maybe edited").

After making or re-checking an answer key, update `FETCHED_FROM` and `LABELLED_BY` in
`refresh.py`.

## Next steps

1. ~~Blind re-check of the answer key~~: done (above).
2. ~~Comment prompt `c2`~~: done (Run 2). It ties with c1, and both go to step 4.
3. ~~Fresh check (step 4)~~: done. c1 stays the default, NFR-10 is met and ADR-0004 is
   confirmed.
4. ~~Backup for comments~~: done (step 5). Groq with reasoning low labels 50-comment batches,
   at 81.5% overall and 83.5% Hindi on the fresh comments.
5. ~~Topic cards~~: done (above).
6. ~~Video scoring~~: done (baseline above).
7. ~~Close M3~~: done (`docs/05-project/m3-summary.md`). Next: M4.
