"""Metrics for gates (spec §8): AUROC, calibration (ECE, Brier, reliability bins),
risk-coverage, bootstrap CIs, and post-hoc calibrators fit on dev only.

Conventions
- ``y`` is 1 when the draft is correct, ``p`` is the gate's P(correct).
- ECE uses 10 equal-width bins on [0, 1], weighted by bin count.
- Selective accuracy at coverage c answers the ceil(c * n) highest-scoring items. Ties are
  handled in expectation (a partially included tie block contributes its mean accuracy),
  so a constant-score gate like no-gate gets the base rate at every coverage rather than an
  accident of item order.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

COVERAGES = (1.0, 0.9, 0.8, 0.6)
ECE_BINS = 10


def _arr(y, p):
    return np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 0.0, 1.0)


def auroc(y, p) -> float | None:
    y, p = _arr(y, p)
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return None
    r = rankdata(p)                                     # average ranks handle ties
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def brier(y, p) -> float:
    y, p = _arr(y, p)
    return float(np.mean((p - y) ** 2))


def reliability(y, p, n_bins: int = ECE_BINS) -> list[dict]:
    y, p = _arr(y, p)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int(m.sum()),
                        "mean_p": float(p[m].mean()), "accuracy": float(y[m].mean())})
    return out


def ece(y, p, n_bins: int = ECE_BINS) -> float:
    n = len(y)
    return float(sum(b["n"] / n * abs(b["accuracy"] - b["mean_p"])
                     for b in reliability(y, p, n_bins)))


def _tie_expected_curve(y, p) -> np.ndarray:
    """acc[k-1] = expected accuracy of the top-k items. Sorting by -p and replacing each
    label by its tie block's mean makes a partially included block count at its mean, so
    every coverage is one cumulative sum."""
    y, p = _arr(y, p)
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    sums = np.add.reduceat(ys, starts)
    sizes = np.diff(np.r_[starts, len(ys)])
    yt = np.repeat(sums / sizes, sizes)
    return np.cumsum(yt) / np.arange(1, len(yt) + 1)


def selective_accuracy(y, p, coverage: float) -> float:
    n = len(y)
    k = max(1, math.ceil(coverage * n))
    return float(_tie_expected_curve(y, p)[k - 1])


def risk_coverage(y, p, points: int = 50) -> list[dict]:
    """Curve of selective accuracy against coverage, for plotting."""
    n = len(y)
    covs = sorted({max(1, round(c * n)) / n for c in np.linspace(0, 1, points + 1)[1:]})
    return [{"coverage": c, "accuracy": selective_accuracy(y, p, c)} for c in covs]


def aurc(y, p) -> float:
    """Area under the risk (1 - accuracy) vs coverage curve over every k = 1..n. Lower is
    better."""
    return float(np.mean(1 - _tie_expected_curve(y, p)))


def summarize(y, p) -> dict:
    return {
        "n": len(y), "base_accuracy": float(np.mean(y)),
        "auroc": auroc(y, p), "ece": ece(y, p), "brier": brier(y, p), "aurc": aurc(y, p),
        **{f"sel_acc@{int(c * 100)}": selective_accuracy(y, p, c) for c in COVERAGES},
    }


# ------------------------------------------------------------------ bootstrap

def bootstrap_ci(y, p, stat, B: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of stat(y, p) over item resamples; resamples where the stat is
    undefined (e.g. AUROC with one class) are dropped."""
    y, p = _arr(y, p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        v = stat(y[i], p[i])
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def paired_bootstrap_diff(y, p_a, p_b, stat=auroc, B: int = 2000, seed: int = 0,
                          alpha: float = 0.05) -> dict:
    """stat(a) - stat(b) on the same resampled items: the right test for 'is gate A better
    than gate B on this eval set', since both gates see identical items."""
    y = np.asarray(y, float)
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        sa, sb = stat(y[i], a[i]), stat(y[i], b[i])
        if sa is not None and sb is not None:
            d.append(sa - sb)
    point_a, point_b = stat(y, a), stat(y, b)
    lo, hi = float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))
    return {"diff": None if point_a is None or point_b is None else point_a - point_b,
            "ci": [lo, hi], "excludes_zero": lo > 0 or hi < 0}


# ------------------------------------------------------------------ calibration

def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """Logistic fit of the label on the gate's raw score (logit of p if p is a
    probability). Fit on dev only."""

    def __init__(self, on_logit: bool = True):
        self.on_logit = on_logit

    def _x(self, s):
        s = np.asarray(s, float)
        return (_logit(s) if self.on_logit else s).reshape(-1, 1)

    def fit(self, s, y):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(y)
        self.const = None
        if len(set(y)) < 2:                 # degenerate: predict the base rate
            self.const = float(np.mean(y))
            return self
        self.m = LogisticRegression(C=1e4).fit(self._x(s), y)
        return self

    def predict(self, s):
        if self.const is not None:
            return np.full(len(s), self.const)
        return self.m.predict_proba(self._x(s))[:, 1]

    def params(self) -> dict:
        if self.const is not None:
            return {"const": self.const}
        return {"a": float(self.m.coef_[0][0]), "b": float(self.m.intercept_[0]),
                "on_logit": self.on_logit}


class Isotonic:
    def fit(self, s, y):
        from sklearn.isotonic import IsotonicRegression
        self.m = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            np.asarray(s, float), np.asarray(y, float))
        return self

    def predict(self, s):
        return self.m.predict(np.asarray(s, float))

    def params(self) -> dict:
        return {"n_thresholds": int(len(self.m.X_thresholds_))}


def crossfit(make, s, y, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold calibrated scores on the fitting split itself, so dev numbers for a
    recalibrated gate are not in-sample. Folds are stratified by label."""
    s, y = np.asarray(s, float), np.asarray(y)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % folds
    out = np.empty(len(y))
    for f in range(folds):
        tr, te = fold != f, fold == f
        if te.any():
            out[te] = make().fit(s[tr], y[tr]).predict(s[te])
    return out
