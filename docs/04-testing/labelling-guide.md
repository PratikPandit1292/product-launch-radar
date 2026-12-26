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

## Videos: overall plus three topics

- `overall`: the reviewer's **final verdict on the whole product**: would they recommend it?
  It is not a count of good and bad points. Several small positives and one serious problem
  (for example overheating) can be negative. Same words as comments: `p`, `n`, `x`.
- `topic_1` to `topic_3`: the three topics the reviewer spends most time on or cares about
  most, in 1 to 3 plain English words (for example `camera`, `battery`, `price`,
  `ride comfort`). Most important first.

You may watch at 2× speed or skip around. You do not have to finish the whole video if the
verdict is clear.
