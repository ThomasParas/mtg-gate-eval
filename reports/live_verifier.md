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
- Opus 5.5 on the 113 holdout questions: $2.49 against a quote of $2.67 (cap $3.15),
  about $0.022 per question.
- Opus 5.5 on the other 99 tune questions: $2.36 against a quote of about $2.30 (cap $2.90).
- Verifier work in total: $5.82. Project total: $24.14 of $25.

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

## Why DeepSeek fails

A verifier only helps if it knows the rules better than the drafter does on the questions
the drafter gets wrong. Given the gold answer, DeepSeek is a good judge (93% agreement with
Opus). Without it, DeepSeek is a weaker Magic rules engine than Sonnet. It mostly
rubber-stamps drafts, and when it objects it is usually wrong.

## Opus 5.5 as verifier: a real gain

Run on the 113 holdout questions only. The 5 pilot questions came from the tune half, so
holdout is unseen. The rule is fixed in advance: escalate when Opus says the draft is
incorrect. Nothing was tuned on these results.

**Correlation caveat.** Opus is also the primary judge, so it may share that judge's blind
spots. The DeepSeek judge's labels are the fairer test and are listed first.

**Its scores spread.** It called 97 drafts correct and 16 incorrect, and no `p_correct`
is exactly 0 or 1. Of the 16 "incorrect" calls, 11 are wrong by the DeepSeek judge and
14 by the Opus judge.

**AUROC on holdout:**

| Labels | Jev | Opus verifier | Mean of both |
|---|---|---|---|
| DeepSeek judge (n=112, 20 wrong) | 0.641 | **0.886** | 0.844 |
| Opus judge (n=113, 24 wrong) | 0.662 | 0.949 | 0.882 |

**Fixed rules on holdout, DeepSeek judge labels:**

| Rule | Answered | Accuracy of answered | Wrong shipped | Right escalated |
|---|---|---|---|---|
| Jev ≥ 0.57 (current) | 87% | 85.6% | 14/20 | 9 |
| Opus doesn't say "incorrect" | 86% | **90.6%** | 9/20 | 5 |
| Jev ≥ 0.57 and Opus doesn't say "incorrect" | 81% | 90.1% | 9/20 | 10 |

**The same rules, Opus judge labels:** 84.5% for Jev, 89.7% for Opus, 89.0% for both
combined. 15/24 wrong answers shipped by Jev, 10/24 by Opus.

- **Opus alone beats Jev at the same coverage.** Accuracy gain over Jev: +5.1 points with
  bootstrap 95% CI [+1.3, +9.4] (DeepSeek judge), and +5.2 [+1.4, +9.8] (Opus judge). It
  ships 5 fewer wrong answers *and* escalates fewer right ones.
- **Adding Jev on top adds nothing.** The combined rule escalates 5 more right answers
  and catches no extra wrong ones (+4.5 [+0.9, +8.9]).
- **It catches some of Jev's misses.** Of the 14 wrong answers Jev passes, Opus flags 5
  (DeepSeek judge); DeepSeek's verifier flagged 0 of 15.
- **About half the errors still get through.** 9 of 20 wrong drafts are passed: Opus
  agrees with Sonnet on those. A stronger verifier narrows the shared-error problem but
  doesn't remove it.

## Opus cut-offs chosen on tune, read off holdout

Opus then scored the whole tune half (104 questions). Cut-offs on its `p_correct` were
chosen on tune, once with each judge's labels, and read off holdout unchanged.

**It holds up on tune.** AUROC is 0.875 by DeepSeek-judge labels and 0.904 by Opus-judge
labels (Jev: 0.725 / 0.722). The fixed "not incorrect" rule also beats Jev on tune: 84.8%
vs 82.1% (DeepSeek judge), answering 88% vs 75%.

**Holdout results, DeepSeek judge labels (n=112, 20 wrong):**

| Rule | Chosen by | Answered | Accuracy of answered | Wrong shipped | Right escalated |
|---|---|---|---|---|---|
| Jev ≥ 0.57 (current) | — | 87% | 85.6% | 14/20 | 9 |
| Opus doesn't say "incorrect" | fixed | 86% | 90.6% | 9/20 | 5 |
| Opus p ≥ 0.72 | 85% target (DeepSeek labels), 90% target (Opus labels) | 84% | 91.5% | 8/20 | 6 |
| Opus p ≥ 0.85 | 90% target (DeepSeek labels) | 80% | 92.2% | 7/20 | 9 |
| Opus p ≥ 0.88 | 95% target (Opus labels) | 75% | 95.2% | 4/20 | 12 |
| Opus p ≥ 0.96 | 95% target (DeepSeek labels) | 25% | 100% | 0/20 | 64 |

Opus-judge labels give the same picture, about one point higher at each row: 91.6%,
93.3%, 95.2%, 100%.

**At the same answer rate, Opus beats Jev by 6–12 points:**

| Questions answered (of 112–113) | Opus accuracy | Jev accuracy, same count |
|---|---|---|
| 94–95 | 91.5% | 85.1% |
| 90 | 92.2% | 85.6% |
| 84 | 95.2% | 85.7% |

Below about 88% coverage, Jev's accuracy stays flat near 85%; tightening Jev doesn't buy
accuracy. Opus's does.

**Caveats.**
- **The cut-offs themselves are unstable.** Bootstrapping tune puts the 90%-target cut-off
  anywhere from 0.30 to 0.96. Holdout results are steady across 0.72–0.88, so the choice
  in that band matters less than the exact number suggests.
- **0.96 over-fits.** One extra point of target on tune drops coverage to 25%. Don't use it.
- **Holdout is small.** 20 wrong answers; one more or fewer moves accuracy by about a
  point. Gains over Jev have 95% ranges whose lower ends are +1.9 (p ≥ 0.72) to +4.5
  (p ≥ 0.88) points.

**Suggested operating point: Opus p ≥ 0.85.** It answers about 80% for about 92–93%
accuracy, the middle of the stable band.

## What's left

- **Cost per answered question.** The gate now costs a Sonnet draft plus an Opus check,
  about $0.022 extra per question, against Jev's near-zero cost.
- **A fresh test set.** Both halves have now informed the choice of verifier. A new batch
  of Cranial Insertion articles would confirm the gain without any reuse.

Scores: `data/gates/live.v2/verify-*.post.jsonl` (git-ignored).
