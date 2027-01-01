# Labelling guide (the answer key, D2)

You label **before** the LLM analyses these comments (M3 step 3), so your answers are not
influenced by it. The rules are the same ones the LLM gets in its prompt
(`extraction.SENTIMENT_RULES` and `OVERALL_RULES`), so you are both judged by one definition.

## Steps

1. `python -m launch_radar.goldset make` writes two sheets to `data\eval\labelling\`.
2. Open `comments.csv` in Excel and fill the `label` column. Open `videos.csv` and fill
   `overall` and `topic_1` to `topic_3`. Leave every other column as it is.
3. Save **as CSV UTF-8** (Excel: File > Save As > "CSV UTF-8 (Comma delimited)"). The plain
   "CSV" format loses Hindi letters, and `save` will tell you if that happened.
4. `python -m launch_radar.goldset save` checks every row. If something is wrong it lists
   the rows and saves nothing. Fix them and run it again.
5. You can stop half-way: `save` stores what is labelled so far, and you can continue later.
   The sheets are deleted 30 days after `make` (they hold YouTube text), so finish within that.

## Comments: one word per row

| Type | Short | Means |
|---|---|---|
| `positive` | `p` | Likes, praises or recommends the product or something about it |
| `neutral` | `n` | No opinion: a question, a plain fact, a joke, "first!", or praise and criticism truly balanced |
| `negative` | `x` | Dislikes or criticises it, or reports a problem |
| `skip` | `s` | You cannot judge it: gibberish, unreadable, or another language |

Judge by the meaning, not single words:

- **Negation:** "not bad at all" is positive; "camera is not that great" is negative.
- **Sarcasm:** "wow, only 2 hours of battery" is negative.
- **Comparison:** judge it for *this* product. "Better than my old phone" is positive.
- **Questions and guesses** are neutral: "Is the mileage good in the city?"
- **About the video, not the product:** "Nice video bro" is neutral, because it says nothing
  about the product. "Great review, now I'll definitely buy it" is positive.
- **Mixed:** pick the stronger feeling. If they are truly equal, use neutral.

Hinglish works the same way:

| Comment | Label |
|---|---|
| camera ekdum mast hai | positive |
| bhai battery backup kaisa hai? | neutral |
| paisa barbaad, heating bahut hoti hai | negative |
| kal hi liya, ab tak sahi chal raha hai | positive |
| iPhone 16 se 17 lena chahiye kya? | neutral |

## Re-check (blind, all comments)

The first accuracy run showed labels that depart from this guide (`evaluation.md`). So every
answer-key comment is labelled a second time, **blind**:

1. `python -m launch_radar.recheck make` writes `data\eval\recheck\comments.csv`, with
   **all** comments in a new order, an empty `label` column, and no first label or AI answer.
   You re-check all of them, not only the ones the AI got "wrong", so the key is not steered
   towards the AI.
2. Label every row by the rules on this page (same Excel steps as above). Don't look at your
   old sheet, the AI's answers or `mistakes.md` while you label.
3. `python -m launch_radar.recheck save` needs every row labelled. Your new label becomes
   `label`, and the first one is kept in `first_label`. It prints how often you agreed with
   yourself, what changed, and the first accuracy run re-scored with the new labels.

**Quick check:** the rules above, in short. Nothing new is added here. A new rule would have
to go into this guide *and* the LLM prompt, so both are judged by one definition.

| If the comment… | Label |
|---|---|
| praises or likes the product or a part of it | positive |
| dislikes or criticises it, or reports a problem with it | negative |
| asks a question or guesses | neutral |
| talks about the video or the creator only ("nice video bro") | neutral |
| is a joke, a plain fact or "first!", with no opinion on the product | neutral |
| compares: what does it say about **this** product? | that side |
| is sarcastic ("wow, only 2 hours of battery") | the meaning, not the words |
| has mixed feelings | the stronger one; neutral only if truly equal |
| is gibberish, unreadable or in another language | skip |

## Fresh check (60 new comments)

These comments were never used to tune a prompt, so they give the fair, final score
(`evaluation.md`, step 4).

1. `python -m launch_radar.freshset make` writes `data\eval\fresh\comments.csv`:
   - 60 comments: 30 English, 27 Hinglish, 3 Devanagari
   - none from the answer key
   - an empty `label` column
2. Label them by the rules on this page, including the quick-check table. Label them before
   any AI result on these comments exists.
3. `python -m launch_radar.freshset save` needs every row labelled and writes
   `eval/labels/fresh_comments.csv` (IDs and labels only).

## Videos: overall plus three topics

- `overall`: the reviewer's **final verdict on the whole product**: would they recommend it?
  It is not a count of good and bad points. Several small positives and one serious problem
  (for example overheating) can be negative. Same words as comments: `p`, `n`, `x`.
- `topic_1` to `topic_3`: the three topics the reviewer spends most time on or cares about
  most, in 1 to 3 plain English words (for example `camera`, `battery`, `price`,
  `ride comfort`). Most important first.

You may watch at 2× speed or skip around. You do not have to finish the whole video if the
verdict is clear.

### What was used in the end: every feature (2026-12-30)

Three topics proved too thin, and the verdict is not always at the end, so the 10 videos
were labelled **feature by feature** instead (the sheet's topic columns were not used):

1. The transcript is read in ten parts (0–10%, 10–20%, …). In each part, every feature the
   reviewer judges is marked positive, negative or average (`neutral`), in a few of our own
   words ("city mileage", "no ventilated seats"). Never copy the reviewer's sentence.
2. The video then gets its `overall` label (as above) and three lists: positive, negative,
   average.
3. Video 1 was labelled by the project owner alone. Videos 2–10 were drafted by Claude in the
   same style from the transcripts, then read and corrected by the owner. A draft not yet
   checked is marked `claude, awaiting human check` and cannot be saved.
4. Each feature gets one standard topic of its product (listed by `launch-radar topics "<product>"`). The
   topics are put on by a person, not by the LLM, because the LLM's work is what is tested.
   Vague items (waiting period, box contents) go to `other`, which is not scored.
5. `python -m launch_radar.videoscore save` checks the draft
   (`data/eval/labelling/video_labels_draft.json`) and writes `eval/labels/videos.csv` and
   `eval/labels/video_aspects.csv`.
