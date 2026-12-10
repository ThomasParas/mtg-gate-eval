# Live set: label audit (2026-12-10)

The live labels come from an Opus judge comparing each draft with a Cranial Insertion judge's
written answer, with DeepSeek as a second judge. These 43 items were audited without a human rules
expert: 30 random items (one of them is also a judge disagreement) and the other 13 items where the
judges disagreed. Question text is not reproduced here; it stays under the git-ignored `data/live/`.

## Graders
- **Fable 5.2 subagents** (two batches, run in-session, no API billing). They saw only the question,
  the judge's answer, card Oracle text and the draft. They did not see either judge's verdict.
- **Mechanical bottom-line check** on all 217: when both the judge's answer and the draft's verdict
  open with a clear yes or no, does the polarity match? No model is involved.

## Results
| Check | Result |
|---|---|
| Fable vs Opus, 30 random items | agree on 29/30; Opus error rate ≈ 3% (Wilson 95% CI 1–17%) |
| 14 judge disagreements | Fable sides with Opus on 11, with DeepSeek on 3 |
| Mechanical, 102 classifiable items | same bottom line: 76, Opus correct on 72 (the other 4 have wrong reasoning or details); opposite bottom line: 26, Opus correct on 2 |
| The 2 "opposite but correct" items | both are drafts whose verdict word contradicts an explanation that matches the judge's answer (ci:4404:q9, ci:4404:q13) |
| Gold issues | none flagged by Fable |
| Not really rules questions | 3 (ci:4386:q3, ci:4386:q11, ci:4389:q9) |

The 3-way majority (Fable, Opus, DeepSeek) overturns Opus on 3 items: ci:4404:q10 → correct,
ci:4404:q9 → wrong, ci:4413:q9 → correct. The net change is +1 correct. Opus labels stand as the
working labels; the measured error is too small to move the cut-off analysis.

## Main finding: drafts that contradict themselves
Fable flagged 8 of 43 audited drafts as contradicting themselves: the verdict states one answer and
the explanation concludes the other, usually the right one. Across all 74 drafts Opus marked wrong,
the Opus rationale describes this pattern in about 41 (a regex count, approximate).

Likely cause: `GEN_SYSTEM` and `GEN_SCHEMA` in `src/mtg_gate/pipeline/run.py` ask for the verdict
*before* the explanation. The model commits to a bottom line, then reasons its way to a different
one. The candidate fix is to put the explanation first and the verdict last. Measuring it needs a
paid re-draft and re-score of the live set.
