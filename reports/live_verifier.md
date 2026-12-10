# Second-model verifier on live v2 drafts (2026-12-10)

**Question.** Jev at 0.57 lets through 26 of the 46 wrong v2 drafts. Those errors mostly
reproduce across prompts (`reports/live_disagreement.md`), so they need a check from a
*different* model. Does a verifier that re-derives the answer catch them?

**Setup.**
- **Command:** `mtg-gate live-verify` (`gates/verify.py`, prompt `verify-v2`).
- **What the verifier sees:** what Jev sees — question, retrieved rules text, draft — and
  never the gold answer. It returns its own conclusion, a short rationale, a verdict
  (correct / incorrect / unsure) and `p_correct`.
- **Labels:** the Opus judge, with the DeepSeek judge as a cross-check.

**Spend.**
- Pilot: 5 questions on each model.
  - The first Opus attempt was refused on all 5 ("reasoning_extraction"), costing $0.079.
    `verify-v1` asked for a written step-by-step analysis, and Opus 5.5 declines to put
    its reasoning in the output. `verify-v2` asks only for a conclusion and a short
    rationale.
- Full run: DeepSeek V4 Pro on the other 212 questions, $0.76 against a quote of $0.81.
- Verifier work in total: $0.97. Project total: $19.30 of $25.

## DeepSeek V4 Pro as verifier: no help

**Its scores barely spread.** 158 of 217 `p_correct` values are exactly 1.0 and 30 are
0.0. It calls 34 drafts incorrect, and only 9 of those are actually wrong. That is 26%,
barely above the 21% base error rate.

**AUROC (higher is better; 0.5 is chance):**

| Labels | Half | Jev | DeepSeek verifier |
|---|---|---|---|
| Opus judge | tune | 0.722 | 0.657 |
| Opus judge | holdout | 0.662 | 0.709 |
| DeepSeek judge | tune | 0.725 | 0.674 |
| DeepSeek judge | holdout | 0.641 | 0.608 |

**Fixed rules on holdout (n=113, 24 wrong; Opus judge labels):**

| Rule | Answered | Accuracy of answered | Wrong shipped | Right escalated |
|---|---|---|---|---|
| Jev ≥ 0.57 (current) | 86% | 84.5% | 15/24 | 7 |
| Verifier doesn't say "incorrect" | 88% | 80.8% | 19/24 | 9 |
| Jev ≥ 0.57 and verifier doesn't say "incorrect" | 81% | 83.7% | 15/24 | 12 |

- **It misses exactly the errors it was meant to catch.** Of the 26 wrong drafts Jev
  passes (both halves), the verifier flags 2; on holdout, 0 of 15.
- **Adding it makes the gate slightly worse.** The combined rule's change in holdout
  accuracy is −1.9 to −0.2 points (bootstrap 95% CI). It escalates more right answers and
  catches no extra wrong ones.
- **Cut-offs chosen on tune don't help either.** They push `p_correct` to 0.99–1.00, which
  escalates half of all questions for about 89% accuracy.

## Why, and what's left

A verifier only helps if it knows the rules better than the drafter does on the questions
the drafter gets wrong. Given the gold answer, DeepSeek is a good judge (93% agreement with
Opus). Without it, DeepSeek is a weaker Magic rules engine than Sonnet. It mostly
rubber-stamps drafts, and when it objects it is usually wrong.

**Opus pilot (5 questions only).** It agreed with both judges on all 5, with spread-out
probabilities (0.02–0.96). On the wrong draft it stated the correct answer. That is too
few questions to conclude anything.

**Cost of an Opus run.** $0.022 per question, so about $2.50 for the 113 holdout
questions it hasn't seen. No tune half is needed for the fixed rule "escalate when Opus
says incorrect".

**Caveat.** Opus is also the primary judge, so it should be scored mainly against the
DeepSeek judge's labels.

Scores: `data/gates/live.v2/verify-*.post.jsonl` (git-ignored).
