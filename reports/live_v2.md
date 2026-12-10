# Live set: drafting prompt v2 vs v1 (2026-12-10)

**v2** (`--prompt v2`) puts the explanation first and the verdict last. It was motivated by the
audit in `live_audit.md`, which found many v1 drafts with an up-front verdict that contradicted
their own explanation. Both versions ran on the same 217 Cranial Insertion questions with the same
drafting model (Sonnet 5.5, medium effort), the same Jev gate (`jev-1.14.0`, post) and the same
two judges. The v2 run cost $4.80 (drafts $2.16, Jev $0.02, Opus $2.34, DeepSeek $0.28), plus
$0.11 for the pilot. Labels are the Opus judge's. DeepSeek is reported as a check.

## Drafts: clearly better
| | tune (104) | holdout (113) | all (217) |
|---|---|---|---|
| accuracy v1 → v2 (Opus) | 63.5% → 78.8% | 68.1% → 78.8% | 65.9% → 78.8% |
| accuracy v1 → v2 (DeepSeek) | 62.5% → 76.0% | 67.3% → 82.1% | 65.0% → 79.2% |
| right only under v1 / only under v2 | 7 / 23 | 3 / 15 | 10 / 38 (McNemar p = 0.0001) |
| wrong drafts that contradict themselves | 25 → 2 | 16 → 6 | 41 → 8 |

Both judges see the same gain on both splits. Cross-judge agreement on v2 is 93.1%, and neither
judge flagged a problem with the answer key.

## Gate: much weaker at ranking
| Jev AUROC | tune | holdout | all |
|---|---|---|---|
| v1 drafts | 0.834 | 0.833 | 0.835 |
| v2 drafts | 0.722 | 0.662 | 0.694 |

Much of Jev's skill on v1 drafts was spotting drafts that contradict themselves, which are easy
to catch. v2 removed most of those. What is left are confident, internally consistent wrong
answers, and Jev scores many of them high: 16 of 46 v2 wrong drafts score ≥ 0.79.

End to end, on all 217 (wrong answers shipped = answered and wrong):

| cut-off | v1 shipped wrong | v2 shipped wrong | v1 answered | v2 answered |
|---|---|---|---|---|
| none | 74 | 46 | 100% | 100% |
| 0.57 (deployed) | 31 | 26 | 75% | 81% |
| 0.64 | 21 | 21 | 66% | 69% |

## Re-picked cut-offs (v2, chosen on tune, applied to holdout)
| target accuracy | cut-off | holdout answered | holdout accuracy | wrong shipped | right escalated |
|---|---|---|---|---|---|
| 85% | 0.51 | 89% | 84.2% | 16/24 | 4 |
| 90% | 0.82 | 35% | 87.5% | 5/24 | 54 |
| 95% | 0.87 | 21% | 87.5% | 3/24 | 68 |

Above about 85%, a higher cut-off escalates far more right answers than wrong ones, and holdout
accuracy stops rising at 87.5%.

## Takeaways
1. **Adopt v2 for drafting.** It is a free prompt change worth about 13 points of accuracy, and
   both judges agree on that.
2. **The gate's eval numbers overstated it.** On dev/test and live v1, part of what Jev detected
   was a formatting failure that the prompt can remove. On cleaner drafts it is a modest filter
   (AUROC ≈ 0.69). Re-measure Jev on v2 drafts before relying on any cut-off.
3. `config/jev_gate.json` (threshold 0.57) was fitted to v1 drafts. It is unchanged. Do not pair
   it with v2 drafts without re-fitting.
