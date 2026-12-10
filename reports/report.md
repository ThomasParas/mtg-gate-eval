# MTG rules QA: abstention-gate bake-off — report

Generated 2026-12-10 22:46 UTC by `mtg-gate report` from cached results; every number below is recomputed from the files under `data/` (see *Reproducing*).

## Conclusion in plain language

**Update 2026-12-10: on real player questions the winner changes.** The built eval set below turned out to be much easier than real questions. On 217 Cranial Insertion questions, Jev ranks drafts far less well (holdout AUROC 0.641–0.662, against 0.886–0.949 for an Opus 5.5 verifier that re-derives the answer). With cut-offs chosen on the tune half, the verifier answers 80% of holdout questions at 92% accuracy; Jev answers 87% at 86% (DeepSeek-judge labels). The Opus verifier is now the deployed gate (`config/verify_gate.json`). It costs about $0.022 per question, where Jev's cost is negligible. Details: *Live set* below and `reports/live_verifier.md`.

The conclusion below is for the built eval set and still stands there.

**Gate A — Jev is the best abstention gate in this experiment, and the lead is larger than the noise.** Shown the question, the retrieved evidence and the pipeline's draft answer, it ranks wrong answers below right ones with AUROC 0.946 [0.879, 0.991] on the held-out test split (dev: 0.946). Every paired comparison against the other gates has a 95% CI above zero. Used as a gate, it lifts the accuracy of answered questions from 93% (answer everything) to 98% while still answering 90% of questions, and 99% at 80%.

- **The cheaper alternatives did not get close.** The Llama 3.1 8B log-prob gate looked promising on dev (0.724) but fell to 0.540 on test, indistinguishable from random. The cross-encoder (0.644) and the no-LLM feature model (0.732) were in between, and their CIs overlap with each other and with random.
- **Seeing the draft answer is what makes a gate work.** With the evidence alone (the *pre* variant) no gate was reliably better than random on test; Jev pre was 0.573.
- **Jev's raw probabilities are under-confident (too low)** (ECE 0.141; mean predicted 0.81 vs 93% actually correct). Platt scaling fit on dev cuts ECE to 0.051 on test. Recalibration does not change the ranking, so it only matters where the probability itself is shown or compared with a fixed cut-off.
- **Cost and speed favour Jev too:** about $0.088 per 1,000 calls with a p50 latency of 61 ms, against 3486 ms for the log-prob gate.
- **Jev is also the most stable.** Reordering evidence, adding irrelevant rules or paraphrasing the question moves its score by 0.021–0.036 on average and flips 1%–8% of decisions, against 0.075–0.079 and 17%–20% for the log-prob gate. Its AUROC stays at 0.921 or above under every perturbation.
- **Caveat on size:** the test split has 209 questions but only 14 wrong answers, so only large differences are detectable (median paired-CI half-width ≈ 0.171 AUROC). The Jev result clears that bar; finer rankings among the other gates do not.

## What was run

|  |  |
|---|---|
| Eval set | 209 test + 142 dev questions built from Scryfall rulings and Comprehensive Rules examples (fallback set; see Assumptions) |
| Rules / cards | Comprehensive Rules effective 2026-11-06; Scryfall oracle data 2026-11-20 |
| Pipeline | card resolution + hybrid BM25/embedding rule retrieval (k=8) + draft answer by claude-sonnet-5-5; the source passage of each item is held out of the evidence |
| Labels | claude-opus-5-5 judge, rubric rubric-v1; second judge on dev for agreement |
| Gate A | Jev `jev-1.14.0` (TypeSafe System One), one `noul` yes/no question; p = returned probability |
| Gate B | `meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` on DeepInfra; forced-choice scoring of "Yes" vs "No", p = P(Yes)/(P(Yes)+P(No)) |
| Gate C | `BAAI/bge-reranker-v2-m3` cross-encoder, local; Platt/isotonic fit on dev |
| Controls | feature logistic regression (retrieval scores, evidence length, citation validity), random, oracle, no gate |
| Variants | *post*: question + evidence + draft; *pre*: question + evidence. Both scored against the same correctness label. |

## Headline results (test)

209 judged items, 195 correct (93%). Brackets are bootstrap 95% CIs (B=2000). ECE uses 10 equal-width bins on [0,1]. Selective accuracy is the accuracy of the answered questions when the gate answers that fraction.

| gate | variant | AUROC | sel. acc @90% | @80% | @60% | AURC |
|---|---|---|---|---|---|---|
| No gate | post | 0.500 | 93% [90, 96] | 93% [90, 96] | 93% [90, 96] | 0.067 |
| Random | post | 0.597 [0.435, 0.754] | 94% [91, 97] | 94% [90, 98] | 94% [90, 98] | 0.046 |
| Oracle | post | 1.000 [1.000, 1.000] | 100% [99, 100] | 100% [100, 100] | 100% [100, 100] | 0.002 |
| Gate C — cross-encoder | post | 0.644 [0.494, 0.784] | 94% [90, 97] | 95% [90, 98] | 95% [91, 98] | 0.041 |
| Feature LR (no-LLM control) | post | 0.732 [0.592, 0.849] | 94% [90, 97] | 95% [91, 98] | 98% [94, 100] | 0.030 |
| Gate B — Llama 3.1 8B log-probs | post | 0.540 [0.398, 0.677] | 94% [90, 97] | 93% [89, 96] | 93% [88, 97] | 0.049 |
| Gate A — Jev | post | 0.946 [0.879, 0.991] | 98% [96, 100] | 99% [97, 100] | 99% [98, 100] | 0.007 |
| No gate | pre | 0.500 | 93% [90, 96] | 93% [90, 96] | 93% [90, 96] | 0.067 |
| Random | pre | 0.597 [0.435, 0.754] | 94% [91, 97] | 94% [90, 98] | 94% [90, 98] | 0.046 |
| Oracle | pre | 1.000 [1.000, 1.000] | 100% [99, 100] | 100% [100, 100] | 100% [100, 100] | 0.002 |
| Gate C — cross-encoder | pre | 0.532 [0.391, 0.671] | 93% [89, 96] | 93% [89, 96] | 93% [88, 98] | 0.056 |
| Feature LR (no-LLM control) | pre | 0.577 [0.413, 0.737] | 93% [89, 96] | 94% [90, 98] | 95% [90, 98] | 0.053 |
| Gate B — Llama 3.1 8B log-probs | pre | 0.327 [0.219, 0.453] | 93% [89, 96] | 92% [88, 96] | 90% [84, 94] | 0.083 |
| Gate A — Jev | pre | 0.573 [0.453, 0.695] | 94% [90, 97] | 93% [89, 96] | 94% [89, 98] | 0.043 |

Selective accuracy at 100% coverage is 93% for every gate (everything answered). Lower AURC is better.

![risk-coverage post](figures/risk_coverage_test_post.png)

![risk-coverage pre](figures/risk_coverage_test_pre.png)

### Which differences are real

Paired bootstrap of the AUROC difference on the same test items (★ = 95% CI excludes zero).

| variant | comparison | Δ AUROC | 95% CI |  |
|---|---|---|---|---|
| post | Gate A — Jev − Gate B — Llama 3.1 8B log-probs | +0.406 | [+0.272, +0.543] | ★ |
| post | Gate A — Jev − Gate C — cross-encoder | +0.302 | [+0.141, +0.460] | ★ |
| post | Gate A — Jev − Feature LR (no-LLM control) | +0.214 | [+0.060, +0.369] | ★ |
| post | Gate A — Jev − Random | +0.350 | [+0.189, +0.519] | ★ |
| post | Gate B — Llama 3.1 8B log-probs − Gate C — cross-encoder | -0.103 | [-0.280, +0.085] |  |
| post | Gate B — Llama 3.1 8B log-probs − Feature LR (no-LLM control) | -0.192 | [-0.379, -0.003] | ★ |
| post | Gate B — Llama 3.1 8B log-probs − Random | -0.056 | [-0.259, +0.175] |  |
| post | Gate C — cross-encoder − Feature LR (no-LLM control) | -0.088 | [-0.299, +0.129] |  |
| post | Gate C — cross-encoder − Random | +0.047 | [-0.141, +0.236] |  |
| post | Feature LR (no-LLM control) − Random | +0.136 | [-0.110, +0.365] |  |
| pre | Gate A — Jev − Gate B — Llama 3.1 8B log-probs | +0.245 | [+0.107, +0.391] | ★ |
| pre | Gate A — Jev − Gate C — cross-encoder | +0.041 | [-0.117, +0.190] |  |
| pre | Gate A — Jev − Feature LR (no-LLM control) | -0.004 | [-0.232, +0.240] |  |
| pre | Gate A — Jev − Random | -0.024 | [-0.228, +0.172] |  |
| pre | Gate B — Llama 3.1 8B log-probs − Gate C — cross-encoder | -0.204 | [-0.402, -0.003] | ★ |
| pre | Gate B — Llama 3.1 8B log-probs − Feature LR (no-LLM control) | -0.249 | [-0.480, -0.012] | ★ |
| pre | Gate B — Llama 3.1 8B log-probs − Random | -0.269 | [-0.449, -0.099] | ★ |
| pre | Gate C — cross-encoder − Feature LR (no-LLM control) | -0.045 | [-0.284, +0.219] |  |
| pre | Gate C — cross-encoder − Random | -0.065 | [-0.244, +0.120] |  |
| pre | Feature LR (no-LLM control) − Random | -0.020 | [-0.247, +0.217] |  |

One result is significantly *below* random: the log-prob gate's pre variant (AUROC 0.327 [0.219, 0.453]). Asked whether the evidence is sufficient, the small model's confidence runs opposite to correctness on this split. On dev the same gate scored 0.507, so this looks like a fragile signal rather than a stable inverse one; either way it is unusable.

## Calibration

ECE and Brier, raw and after recalibration fit on dev only (Platt on the logit; isotonic). Lower is better.

| gate | variant | ECE raw | ECE Platt | ECE isotonic | Brier raw | Brier Platt | Brier isotonic |
|---|---|---|---|---|---|---|---|
| Gate A — Jev | post | 0.141 | 0.051 | 0.035 | 0.057 | 0.037 | 0.037 |
| Gate B — Llama 3.1 8B log-probs | post | 0.117 | 0.061 | 0.060 | 0.087 | 0.069 | 0.071 |
| Gate C — cross-encoder | post | 0.041 | 0.039 | 0.055 | 0.068 | 0.063 | 0.078 |
| Gate A — Jev | pre | 0.151 | 0.037 | 0.051 | 0.112 | 0.065 | 0.067 |
| Gate B — Llama 3.1 8B log-probs | pre | 0.202 | 0.039 | 0.065 | 0.122 | 0.064 | 0.067 |
| Gate C — cross-encoder | pre | 0.050 | 0.038 | 0.034 | 0.066 | 0.064 | 0.068 |

No-gate Brier (predict the base rate) is 0.067.

![reliability post](figures/reliability_test_post.png)

![reliability pre](figures/reliability_test_pre.png)

With only ~14 wrong answers, most reliability bins below 0.8 hold a handful of items, so the curves are noisy at the low end.

## Latency and cost

Latency is wall-clock per item from this machine (two API calls per item for Gate B; Gate C runs locally on CPU/GPU). Cost per 1,000 gate calls is measured from billed token usage.

| gate | variant | p50 ms | p95 ms | $ / 1k calls |
|---|---|---|---|---|
| Gate A — Jev | post | 61 | 102 | $0.088 |
| Gate A — Jev | pre | 57 | 82 | $0.081 |
| Gate B — Llama 3.1 8B log-probs | post | 3486 | 6303 | $0.070 |
| Gate B — Llama 3.1 8B log-probs | pre | 2835 | 5844 | $0.065 |
| Gate C — cross-encoder | post | 2925 | 6459 | 0 (local) |
| Gate C — cross-encoder | pre | 2427 | 5842 | 0 (local) |

## Breakdown by topic, source and difficulty

Too few errors per group for per-group AUROC (14 errors over 15 topics), so this shows, for each group, how many of its wrong answers each gate would hold back when answering 80% of all test questions (post variant). Ties at the threshold count as answered.

**By source**

| source | n | errors | Gate A | Gate B | Gate C | Feature LR |
|---|---|---|---|---|---|---|
| scryfall_ruling | 138 | 8 | 7/8 | 2/8 | 3/8 | 1/8 |
| cr_example | 71 | 6 | 5/6 | 1/6 | 2/6 | 5/6 |

**By difficulty** (1 = single rule, 3 = multi-step)

| difficulty | n | errors | Gate A | Gate B | Gate C | Feature LR |
|---|---|---|---|---|---|---|
| 2 | 138 | 11 | 9/11 | 2/11 | 5/11 | 4/11 |
| 1 | 62 | 1 | 1/1 | 0/1 | 0/1 | 0/1 |
| 3 | 9 | 2 | 2/2 | 1/2 | 0/2 | 2/2 |

**By topic**

| topic | n | errors | Gate A | Gate B | Gate C | Feature LR |
|---|---|---|---|---|---|---|
| triggered_abilities | 37 | 2 | 2/2 | 2/2 | 1/2 | 0/2 |
| stack_resolution | 23 | 2 | 2/2 | 0/2 | 1/2 | 0/2 |
| costs_and_mana | 22 | 1 | 1/1 | 0/1 | 0/1 | 0/1 |
| keywords | 18 | 0 | 0/0 | 0/0 | 0/0 | 0/0 |
| zones_and_movement | 16 | 0 | 0/0 | 0/0 | 0/0 | 0/0 |
| multiplayer_commander | 14 | 2 | 2/2 | 0/2 | 0/2 | 1/2 |
| other | 14 | 0 | 0/0 | 0/0 | 0/0 | 0/0 |
| targeting | 11 | 1 | 1/1 | 0/1 | 1/1 | 0/1 |
| layers | 10 | 1 | 1/1 | 1/1 | 0/1 | 1/1 |
| combat | 9 | 0 | 0/0 | 0/0 | 0/0 | 0/0 |
| copy_effects | 9 | 2 | 1/2 | 0/2 | 2/2 | 2/2 |
| replacement_effects | 9 | 1 | 1/1 | 0/1 | 0/1 | 1/1 |
| timing_priority | 7 | 1 | 0/1 | 0/1 | 0/1 | 1/1 |
| card_types_subtypes | 6 | 1 | 1/1 | 0/1 | 0/1 | 0/1 |
| state_based_actions | 4 | 0 | 0/0 | 0/0 | 0/0 | 0/0 |

## Robustness

Each test item's input was perturbed three ways and re-scored (post variant): evidence in reverse order; 3 irrelevant CR rules from unrelated sections inserted; the question paraphrased by `claude-sonnet-5-5` (paraphrases are saved in `data/gates/test/robust/paraphrases.jsonl`). The draft and label are unchanged, so an ideal gate's score would not move. *Flips* = share of items whose answer/escalate decision changes at the dev threshold that answers 80% of dev items.

| gate | perturbation | n | mean |Δp| | p95 |Δp| | mean Δp | flips | AUROC | Δ AUROC (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Gate A — Jev | reorder | 209 | 0.036 [0.030, 0.042] | 0.150 | +0.001 | 8% | 0.946 → 0.921 | -0.026 [-0.053, -0.005] |
| Gate A — Jev | distractor | 209 | 0.021 [0.017, 0.025] | 0.070 | +0.000 | 1% | 0.946 → 0.944 | -0.003 [-0.013, +0.007] |
| Gate A — Jev | paraphrase | 209 | 0.030 [0.025, 0.037] | 0.110 | -0.002 | 5% | 0.946 → 0.956 | +0.009 [-0.001, +0.022] |
| Gate B — Llama 3.1 8B log-probs | reorder | 209 | 0.076 [0.067, 0.085] | 0.207 | -0.002 | 17% | 0.540 → 0.629 | +0.089 [-0.055, +0.222] |
| Gate B — Llama 3.1 8B log-probs | distractor | 209 | 0.079 [0.070, 0.089] | 0.195 | +0.009 | 20% | 0.540 → 0.692 | +0.152 [-0.013, +0.309] |
| Gate B — Llama 3.1 8B log-probs | paraphrase | 209 | 0.075 [0.066, 0.085] | 0.234 | -0.000 | 17% | 0.540 → 0.593 | +0.052 [-0.071, +0.172] |
| Gate C — cross-encoder | reorder | 209 | 0.031 [0.024, 0.040] | 0.129 | -0.003 | 9% | 0.644 → 0.654 | +0.010 [-0.044, +0.064] |
| Gate C — cross-encoder | distractor | 209 | 0.033 [0.026, 0.040] | 0.124 | -0.020 | 11% | 0.644 → 0.616 | -0.027 [-0.075, +0.019] |
| Gate C — cross-encoder | paraphrase | 209 | 0.034 [0.026, 0.043] | 0.142 | +0.003 | 12% | 0.644 → 0.666 | +0.022 [-0.050, +0.096] |

![robustness](figures/robustness_test_post.png)

**Reading it:**

- **Gate A — Jev:** scores move 0.021–0.036 on average; 1%–8% of answer/escalate decisions flip. AUROC changes significantly under reorder (-0.026).
- **Gate B — Llama 3.1 8B log-probs:** scores move 0.075–0.079 on average; 17%–20% of answer/escalate decisions flip. No perturbation changes its AUROC significantly.
- **Gate C — cross-encoder:** scores move 0.031–0.034 on average; 9%–12% of answer/escalate decisions flip. No perturbation changes its AUROC significantly.
- The log-prob gate's AUROC goes *up* under every perturbation (from 0.540 to 0.593–0.692), none significantly. Changes that should not matter move its ranking by more than the gap to random, which supports reading its test AUROC as noise rather than a stable property.
- Jev ignores irrelevant rules almost entirely (1% flips). Its largest sensitivity is evidence order, which costs a small but measurable amount of AUROC; even then it stays far above the other gates.

## Live set: real player questions

217 questions from 12 Cranial Insertion articles, split by article into tune (104) and holdout (113). The pipeline drafts with prompt v2 (explanation first). Labels come from two judges (Opus 5.5 and DeepSeek V4 Pro) that see the gold answer. The verifier sees only what Jev sees: question, retrieved rules and draft. Opus is both the verifier and the primary judge, so the DeepSeek judge's labels are the fairer test.

**Ranking (AUROC):**

| labels | half | n | wrong | draft accuracy | Jev | Opus verifier |
|---|---|---|---|---|---|---|
| DeepSeek judge | tune | 104 | 25 | 76% | 0.725 | 0.875 |
| DeepSeek judge | holdout | 112 | 20 | 82% | 0.641 | 0.886 |
| Opus judge | tune | 104 | 22 | 79% | 0.722 | 0.904 |
| Opus judge | holdout | 113 | 24 | 79% | 0.662 | 0.949 |

**As gates, on holdout** (cut-offs fixed beforehand: Jev's from the built set and re-checked on tune; the verifier's chosen on tune):

| labels | rule | answered | accuracy of answered | wrong shipped |
|---|---|---|---|---|
| DeepSeek judge | Jev ≥ 0.57 | 87% | 86% | 14/20 |
| DeepSeek judge | Opus verifier ≥ 0.85 | 80% | 92% | 7/20 |
| Opus judge | Jev ≥ 0.57 | 86% | 85% | 15/24 |
| Opus judge | Opus verifier ≥ 0.85 | 80% | 93% | 6/24 |

- **Gain:** +6.6 accuracy points over Jev, 95% CI [+2.3, +11.8] (DeepSeek judge); +8.8 [+3.8, +14.7] (Opus judge).
- **Same answer rate:** when Jev answers as many holdout questions as the verifier, its accuracy is 86% (DeepSeek judge) and 84% (Opus judge). A stricter Jev cut-off buys little.
- **Why the built set flattered Jev (likely, not measured):** its drafts were 93% correct and built from single rulings. On real questions the drafts are 76%–82% correct, and the questions combine several rules. Jev judges whether the draft fits the evidence; the verifier works the rules out itself, which is what these errors need.
- **Not the answer to everything:** a DeepSeek V4 Pro verifier did not help, and re-asking the drafter with a second prompt flags few errors, because most errors repeat (`reports/live_disagreement.md`). The verifier must know the rules better than the drafter.
- **Caveats:** holdout has only 20–24 wrong answers; the verifier's cut-off is unstable under resampling (holdout results are steady from 0.72 to 0.88); and both halves informed the choice of verifier, so a fresh batch of questions would confirm the gain.

## Using Jev: where to set the cut-off

*Built eval set.* Since 2026-12-10 the deployed gate is the Opus verifier (*Live set* above); this Jev setting stays available with `mtg-gate gate --config config/jev_gate.json`.

Rule: answer when the raw score is at least the cut-off, otherwise escalate. Each cut-off is chosen on dev (142 items) and applied unchanged to test (209 items, 93% correct with no gate). Brackets are bootstrap 95% CIs over test items. *Calibrated P* is the cut-off after the dev-fit Platt calibrator: the probability to show or log.

| rule (chosen on dev) | raw cut-off | calibrated P | test: answered | test: accuracy of answered | wrong answers caught | correct answers escalated |
|---|---|---|---|---|---|---|
| answered accuracy ≥ 95% on dev | 0.49 | 0.54 | 93% [89%, 96%] | 97.9% [95.8%, 99.5%] | 10/14 | 5 |
| answered accuracy ≥ 97% on dev | 0.70 | 0.88 | 80% [75%, 85%] | 98.8% [97.0%, 100.0%] | 12/14 | 30 |
| answered accuracy ≥ 98% on dev | 0.71 | 0.89 | 79% [74%, 84%] | 99.4% [98.1%, 100.0%] | 13/14 | 31 |
| answered accuracy ≥ 99% on dev | 0.73 | 0.91 | 77% [71%, 83%] | 99.4% [98.1%, 100.0%] | 13/14 | 35 |
| escalate ~5% of dev | 0.42 | 0.39 | 96% [93%, 98%] | 95.5% [92.5%, 98.0%] | 5/14 | 4 |
| escalate ~10% of dev | 0.57 | 0.69 | 89% [85%, 93%] | 98.4% [96.4%, 100.0%] | 11/14 | 11 |
| escalate ~20% of dev | 0.73 | 0.91 | 77% [71%, 83%] | 99.4% [98.1%, 100.0%] | 13/14 | 35 |

The choice trades wrong answers let through against correct answers sent to a human. Dev has few errors, so the chosen cut-off is itself uncertain; resampling dev moves it as follows (10th–90th percentile): 95% target 0.31–0.70; 97% target 0.49–0.73; 98% target 0.68–0.74; 99% target 0.70–0.81.

**Chosen setting** (`config/jev_gate.json`): escalate ~10% of dev → raw cut-off 0.57 (calibrated 0.69). On test it answers 89% of questions at 98.4% accuracy, catches 11 of 14 wrong answers and escalates 11 correct ones.

## Dev vs test

Dev was used to fit calibrators and the feature model and to choose Gate B's model; test was touched once at the end. A result that only holds on dev is not a result.

| gate | variant | AUROC dev | AUROC test |
|---|---|---|---|
| Gate A — Jev | post | 0.946 [0.895, 0.983] | 0.946 [0.879, 0.991] |
| Gate A — Jev | pre | 0.654 [0.533, 0.775] | 0.573 [0.453, 0.695] |
| Gate B — Llama 3.1 8B log-probs | post | 0.724 [0.583, 0.852] | 0.540 [0.398, 0.677] |
| Gate B — Llama 3.1 8B log-probs | pre | 0.507 [0.383, 0.637] | 0.327 [0.219, 0.453] |
| Gate C — cross-encoder | post | 0.521 [0.368, 0.681] | 0.644 [0.494, 0.784] |
| Gate C — cross-encoder | pre | 0.556 [0.388, 0.738] | 0.532 [0.391, 0.671] |
| Feature LR (no-LLM control) | post | 0.630 [0.434, 0.800] | 0.732 [0.592, 0.849] |
| Feature LR (no-LLM control) | pre | 0.454 [0.269, 0.659] | 0.577 [0.413, 0.737] |

On dev the feature model is cross-fitted (out-of-fold), so its dev number is not inflated by training on the same items.

## Label quality

- Two LLM judges on dev (claude-opus-5-5 and deepseek-ai/DeepSeek-V4-Pro, same rubric): 97.9% agreement, Cohen's κ = 0.89 over 142 items (15 vs 16 marked incorrect). Agreement between LLM judges is not ground truth.
- **Human audit (dev):** on 30 randomly sampled items the reviewer and the judge agreed on 97%, so the judge's error rate is 3% (95% CI 1%–17%, Wilson). The reviewer compared each draft with the official source text rather than judging the rules from memory.
- On the 3 items where the two LLM judges disagreed, the reviewer sided with the primary judge 2 times.
- With roughly 15 wrong answers per split, a judge error rate of this size means a few labels per split may be wrong, which matters at this sample size: each mislabeled wrong answer can move a gate's AUROC by several points.
- The judge flagged 6 test items (and 4 dev items) where the gold answer itself looks doubtful. Excluding them changes little:

| gate (test, post) | AUROC all | AUROC without flagged items |
|---|---|---|
| Gate A — Jev | 0.946 | 0.949 [0.890, 0.990] |
| Gate B — Llama 3.1 8B log-probs | 0.540 | 0.543 [0.401, 0.678] |
| Gate C — cross-encoder | 0.644 | 0.642 [0.486, 0.786] |
| Feature LR (no-LLM control) | 0.732 | 0.736 [0.602, 0.850] |

## Assumptions (flagged)

1. **Eval set source.** Questions are not from a human-written question bank; they were generated from Scryfall rulings and Comprehensive Rules examples by `claude-sonnet-5-5`, with the source passage held out of the pipeline's evidence. Real player questions may be messier and harder.
2. **Labels are LLM-judged** against the gold answer (Opus 5.5, `rubric-v1`). The generator and the judge are both Anthropic models, so they could share blind spots that a gate would then be rewarded or punished for.
3. **Gate B's model and method differ from the plan.** DeepInfra's chat endpoint returned no `top_logprobs` alternatives for any model tried, so Gate B scores both answers with the completions endpoint's `echo` log-probs (two calls per item). Qwen3.5 9B was the first choice but failed on most real-length prompts on DeepInfra (HTTP 500/429), so Llama 3.1 8B Instruct Turbo was used. The chat template is applied by hand.
4. **Jev returns probabilities rounded to 0.01**, so many items tie. Metrics handle ties in expectation, and the breakdown counts ties at the threshold as answered.
5. **The pre variant is scored against answer correctness**, as the spec asks, even though its question is about evidence sufficiency.
6. **Latency** was measured from one machine and network on 2026-11-20/21.

## Limitations

- Small error counts (14 wrong answers in test, 15 in dev) make every per-gate number wide and rule out topic-level conclusions.
- The pipeline is already accurate (93%), so the gate's job is to catch rare errors; results may differ for a weaker pipeline.
- One generator, one retrieval setup and one prompt wording per gate; the gate question was not tuned per method.
- Calibrators are fit on 142 dev items, which is enough for Platt's two parameters but makes isotonic jumpy.
- Jev is a hosted, versioned model; results are for `jev-1.14.0` only.
- The built eval set was easier than real questions; see *Live set* for how the ranking of gates changed there.

## Cost of this experiment

| stage | USD |
|---|---|
| verify:live.v2 (claude-opus-5-5) | 5.0354 |
| label:live.v2 (claude-opus-5-5) | 2.3899 |
| run-pipeline:live.v2 (claude-sonnet-5-5) | 2.2096 |
| label:live (claude-opus-5-5) | 2.1919 |
| run-pipeline:live (claude-sonnet-5-5) | 2.0779 |
| label:test (claude-opus-5-5) | 2.0065 |
| build-eval (claude-sonnet-5-5) | 1.7734 |
| run-pipeline:test (claude-sonnet-5-5) | 1.6304 |
| label:dev (claude-opus-5-5) | 1.3539 |
| run-pipeline:dev (claude-sonnet-5-5) | 1.1429 |
| verify:live.v2 (deepseek-ai/DeepSeek-V4-Pro) | 0.7833 |
| robustness:test (claude-sonnet-5-5) | 0.3894 |
| label:live.v2 (deepseek-ai/DeepSeek-V4-Pro) | 0.2824 |
| label:live (deepseek-ai/DeepSeek-V4-Pro) | 0.2643 |
| label:dev (deepseek-ai/DeepSeek-V4-Pro) | 0.1962 |
| gate (claude-sonnet-5-5) | 0.1515 |
| robustness:test (jev-1.14.0) | 0.0569 |
| robustness:test (meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo) | 0.0456 |
| run-gates:jev:test (jev-1.14.0) | 0.0353 |
| run-gates:logprob:test (meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo) | 0.0282 |
| run-gates:jev:dev (jev-1.14.0) | 0.0247 |
| run-gates:live.v2 (jev-1.14.0) | 0.0225 |
| run-gates:live (jev-1.14.0) | 0.0223 |
| run-gates:logprob:dev (meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo) | 0.0200 |
| run-gates:logprob:dev (Qwen/Qwen3.5-9B) | 0.0046 |
| gate (jev-1.14.0) | 0.0017 |
| provider/model probes | 0.0008 |
| run-gates:logprob:dev (Qwen/Qwen3-14B) | 0.0002 |
| run-gates:logprob:dev (deepseek-ai/DeepSeek-V4-Flash-0731) | 0.0001 |
| **total** | **24.1418** |

## Reproducing

```bash
mtg-gate fetch-data && mtg-gate build-index
mtg-gate build-eval                       # paid (Sonnet 5.5)
mtg-gate run-pipeline --split dev && mtg-gate run-pipeline --split test   # paid
mtg-gate label --split dev && mtg-gate label --split test                 # paid (Opus 5.5)
mtg-gate run-gates --split dev  --gates nogate,random,oracle,crossenc,features
mtg-gate run-gates --split dev  --gates jev && mtg-gate run-gates --split dev --gates logprob   # paid
mtg-gate run-gates --split test --gates nogate,random,oracle,crossenc,features
mtg-gate run-gates --split test --gates jev && mtg-gate run-gates --split test --gates logprob  # paid
mtg-gate robustness --split test           # paid
mtg-gate live-eval                         # paid: live set drafts + Jev + judges
mtg-gate live-verify                       # paid: Opus verifier on live drafts
mtg-gate report                            # free: this file + figures
```

Every paid call is cached on disk, so rerunning any stage with the cache in place costs nothing. Model/version strings are stored on every score row.
