# Does v1–v2 disagreement catch what Jev misses? (live set, 2026-12-10)

**Question.** At the 0.57 cut-off, Jev lets through wrong v2 drafts it scores as confident:
15 of 24 on holdout. Every live question has two drafts, one from prompt v1 and one
from v2. If they reach different conclusions, the model is unsure. Does escalating on
disagreement catch those errors?

**Method (no API spend).**
- **Grader:** two Fable subagents compared the v1 and v2 answers to each of the 217
  questions. They saw only the question and the two answers, in random A/B order, with
  no gold answer and no labels.
- **Labels:** each pair is *same*, *different* or *partial* (multi-part questions that
  differ on one part). Where an answer's verdict contradicted its own explanation, the
  grader used the explanation's conclusion. That removes the v1 self-contradiction
  confound.
- **Sanity checks:**
  - On the 133 questions where both drafts are labelled correct, the grader flagged
    **0** as different, so there were no false disagreements.
  - It agreed with a mechanical yes/no check on 109 of the 134 pairs that check could
    classify.
- **Caveat:** the grader read long explanations (over 1,000 characters) as their first
  600 and last 350 characters.
- **Rule:** the cut-off and rule were judged on tune and read off holdout. Labels are
  the Opus judge's labels of the v2 draft.

## Results

The drafts disagree on 19 of 217 questions (9%):

| | Tune (n=104) | Holdout (n=113) |
|---|---|---|
| Questions where v1 and v2 disagree | 10 | 9 |
| v2 accuracy when they disagree | 30% | 44% |
| v2 accuracy when they agree | 84% | 82% |

| Holdout rule | Answered | Accuracy of answered | Wrong shipped | Right escalated |
|---|---|---|---|---|
| Jev ≥ 0.57 (current) | 86% | 84.5% | 15/24 | 7 |
| Drafts agree (no Jev) | 92% | 81.7% | 19/24 | 4 |
| Jev ≥ 0.57 and drafts agree | 81% | 85.7% | 13/24 | 11 |
| Jev ≥ 0.51 and drafts agree | 83% | 86.2% | 13/24 | 8 |

Adding the disagreement rule to Jev changes holdout accuracy of answered questions by
+1.2 points (bootstrap 95% CI −0.8 to +4.2): not distinguishable from zero.

## What it means

- **Disagreement is a precise signal but a rare one.** When the drafts disagree, v2 is
  usually wrong. But it only fires on 9% of questions.
- **Most errors are reproducible.** 34 of the 46 wrong v2 drafts reach the *same*
  conclusion as v1, even though the prompts differ. Of the 26 wrong v2 drafts that Jev
  passes at 0.57 (across both halves), disagreement flags only 4. The model is
  consistently wrong on these questions, not randomly wrong.
- **So re-asking the same model is unlikely to pay off.** Sampling more v2 drafts and
  escalating on disagreement (the paid follow-up) is not worth running: the errors it
  would need to catch mostly don't change between drafts.
- **The next signal must be independent of the drafting model.** Options include a
  different model checking the answer, or a check against retrieved rules text.

Per-question grades are in `data/labels/agreement_v1_v2_fable.jsonl` (git-ignored). They quote
draft text about Cranial Insertion questions.
