"""Metric definitions against hand-computed values; baselines behave as references."""

import numpy as np
import pytest

from mtg_gate.eval import metrics as M
from mtg_gate.gates.baselines import NoGate, OracleGate, RandomGate
from mtg_gate.pipeline.record import PipelineRecord

Y = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]


def test_auroc_perfect_inverted_ties_and_degenerate():
    assert M.auroc(Y, Y) == 1.0
    assert M.auroc(Y, [1 - v for v in Y]) == 0.0
    assert M.auroc(Y, [0.5] * 10) == 0.5                    # all tied -> chance
    assert M.auroc([1, 1], [0.2, 0.9]) is None              # one class: undefined
    # 2 pos (0.9, 0.4), 2 neg (0.6, 0.1): pairs won 3 of 4
    assert M.auroc([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1]) == 0.75


def test_selective_accuracy_and_constant_gate_gets_base_rate():
    base = np.mean(Y)
    for c in M.COVERAGES:
        assert M.selective_accuracy(Y, [1.0] * 10, c) == pytest.approx(base)
    # oracle is perfect while coverage <= share of correct items (7/10), not beyond
    assert M.selective_accuracy(Y, Y, 0.6) == 1.0
    assert M.selective_accuracy(Y, Y, 0.9) == pytest.approx(7 / 9)
    # oracle at 100% coverage is just the base rate
    assert M.selective_accuracy(Y, Y, 1.0) == pytest.approx(base)
    # top 2 of [0.9 (1), 0.8 (0), 0.1 (1)] -> 1/2
    assert M.selective_accuracy([1, 0, 1], [0.9, 0.8, 0.1], 0.6) == 0.5


def test_ece_brier_reliability():
    y, p = [1, 0, 1, 1], [0.95, 0.95, 0.15, 0.15]
    # bin 9: mean_p .95, acc .5 ; bin 1: mean_p .15, acc 1.0  -> ece = .5*.45 + .5*.85
    assert M.ece(y, p) == pytest.approx(0.5 * 0.45 + 0.5 * 0.85)
    assert M.brier([1, 0], [1.0, 0.0]) == 0.0
    assert sum(b["n"] for b in M.reliability(y, p)) == 4


def test_aurc_orders_gates():
    assert M.aurc(Y, Y) < M.aurc(Y, [0.5] * 10) < M.aurc(Y, [1 - v for v in Y])


def test_bootstrap_and_paired_diff():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    good = y * 0.5 + rng.random(200)          # informative, not separable
    noise = rng.random(200)
    lo, hi = M.bootstrap_ci(y, good, M.auroc, B=300)
    assert lo < M.auroc(y, good) < hi
    d = M.paired_bootstrap_diff(y, good, noise, B=300)
    assert d["diff"] > 0.2 and d["excludes_zero"]
    same = M.paired_bootstrap_diff(y, noise, noise, B=100)
    assert same["diff"] == 0 and not same["excludes_zero"]


def test_calibrators_fit_and_crossfit():
    rng = np.random.default_rng(2)
    s = rng.random(400)
    y = (rng.random(400) < s ** 2).astype(int)              # miscalibrated raw score
    for make in (lambda: M.Platt(on_logit=False), M.Isotonic):
        cal = M.crossfit(make, s, y)
        assert len(cal) == 400 and 0 <= cal.min() and cal.max() <= 1
        assert M.ece(y, cal) < M.ece(y, s)                  # recalibration helps
    assert M.Platt().fit([0.2, 0.4], [1, 1]).predict([0.3])[0] == 1.0  # one class


def _rec(i):
    return PipelineRecord(item_id=f"it{i}", question="q", cards=[], rules=[], draft=None,
                          held_out={})


def test_baselines():
    recs = [_rec(i) for i in range(50)]
    r1 = [RandomGate().score(r).p_correct for r in recs]
    assert r1 == [RandomGate().score(r).p_correct for r in recs]      # deterministic
    assert len(set(r1)) == 50 and all(0 <= v < 1 for v in r1)
    assert NoGate().score(recs[0]).p_correct == 1.0
    assert OracleGate({"it0": False}).score(recs[0]).p_correct == 0.0
