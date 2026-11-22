"""Score gates over pipeline records and build the results table (spec §8, milestone 4).

Scoring writes ``data/gates/<split>/<gate>.<variant>.jsonl`` (cached per input, so reruns
are free). Evaluation joins scores with the primary judge's correctness labels and reports,
per gate and variant: AUROC, ECE (10 equal-width bins), Brier, AURC and selective accuracy at
100/90/80/60% coverage, each with a bootstrap 95% CI; the same after Platt and isotonic
recalibration fit on dev only (cross-fitted when the split *is* dev); latency p50/p95; cost
per 1,000 calls; and paired-bootstrap AUROC differences between gates.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone

import numpy as np

from mtg_gate.eval import metrics as M
from mtg_gate.eval.labels import JUDGE_MODEL, RUBRIC_VERSION, load_labels
from mtg_gate.gates.base import (GATES_DIR, GateError, ScoreRow, load_scores, scores_path,
                                 write_scores)

MAX_CONSECUTIVE_ERRORS = 5
from mtg_gate.gates.crossenc import FeatureLR, features
from mtg_gate.pipeline.record import PipelineRecord

TRAINED_GATES = {"features"}          # p_correct comes from a model fit on dev labels
REFERENCE_GATES = {"nogate", "random", "oracle"}
BOOT = 2000


def labels_for(split: str) -> dict[str, bool]:
    """Correctness labels the gates are scored against: primary judge, judged items only
    (records with no draft or a skipped judge call are excluded and counted)."""
    return {l.item_id: bool(l.correct) for l in load_labels(split) if l.status == "judged"}


def score_records(gate, recs: list[PipelineRecord], split: str, variant: str,
                  on_item: Callable[[int, ScoreRow], None] | None = None) -> list[ScoreRow]:
    rows, errors, streak = [], [], 0
    for n, rec in enumerate(recs, 1):
        try:
            r = gate.score(rec)
            streak = 0
        except GateError as e:
            errors.append(rec.item_id)
            streak += 1
            print(f"  [error] {gate.name}.{variant} {e}")
            if streak >= MAX_CONSECUTIVE_ERRORS:
                write_scores(rows, split, gate.name, variant)
                raise GateError(f"{streak} consecutive provider errors; stopping. "
                                f"{len(rows)} items scored and saved; rerun to resume.") from e
            continue
        row = ScoreRow(rec.item_id, gate.name, variant, float(r.p_correct), float(r.latency_ms),
                       r.cost_usd, getattr(gate, "model_version", None) or getattr(gate, "model", None),
                       r.raw)
        rows.append(row)
        if on_item:
            on_item(n, row)
    write_scores(rows, split, gate.name, variant)
    if errors:
        print(f"  {len(errors)} {gate.name}.{variant} items failed (not cached; rerun retries "
              f"them): {errors}")
    return rows


def score_features(recs_by_split: dict[str, list[PipelineRecord]], split: str,
                   variant: str) -> list[ScoreRow]:
    """Feature-LR control: out-of-fold on dev, fit-on-dev for any other split."""
    dev_lab = labels_for("dev")
    dev = [r for r in recs_by_split["dev"] if r.item_id in dev_lab]
    Xd = [features(r, variant) for r in dev]
    yd = np.array([dev_lab[r.item_id] for r in dev], int)
    if split == "dev":
        p = _crossfit_lr(Xd, yd)
        targets = dev
    else:
        targets = recs_by_split[split]
        p = FeatureLR().fit(Xd, yd).predict([features(r, variant) for r in targets])
    coefs = FeatureLR().fit(Xd, yd).coefs()
    rows = [ScoreRow(r.item_id, "features", variant, float(pi), 0.0, 0.0, "logreg-v1",
                     {"features": features(r, variant), "coefs_full_dev_fit": coefs})
            for r, pi in zip(targets, p)]
    write_scores(rows, split, "features", variant)
    return rows


def _crossfit_lr(X: list[dict], y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % folds
    out = np.empty(len(y))
    for f in range(folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        out[te] = FeatureLR().fit([X[i] for i in tr], y[tr]).predict([X[i] for i in te])
    return out


# ------------------------------------------------------------------ evaluation

def _ci(y, p, stat):
    return M.bootstrap_ci(y, p, stat, B=BOOT, seed=0)


def _calibrated(gate: str, variant: str, split: str, ids: list[str], p: np.ndarray,
                y: np.ndarray) -> dict[str, np.ndarray]:
    """Platt and isotonic versions of p for this split, fit on dev only."""
    if gate in REFERENCE_GATES or gate in TRAINED_GATES:
        return {}
    if split == "dev":
        return {"platt": M.crossfit(M.Platt, p, y), "isotonic": M.crossfit(M.Isotonic, p, y)}
    if not scores_path("dev", gate, variant).exists():
        return {}
    dev_lab = labels_for("dev")
    d = [s for s in load_scores("dev", gate, variant) if s.item_id in dev_lab]
    ps, ys = np.array([s.p_correct for s in d]), np.array([dev_lab[s.item_id] for s in d], int)
    return {"platt": M.Platt().fit(ps, ys).predict(p), "isotonic": M.Isotonic().fit(ps, ys).predict(p)}


def _block(y, p) -> dict:
    s = M.summarize(y, p)
    s["ci"] = {"auroc": _ci(y, p, M.auroc), "ece": _ci(y, p, M.ece), "brier": _ci(y, p, M.brier),
               "aurc": _ci(y, p, M.aurc),
               **{f"sel_acc@{int(c * 100)}": _ci(y, p, lambda a, b, c=c: M.selective_accuracy(a, b, c))
                  for c in M.COVERAGES}}
    s["reliability"] = M.reliability(y, p)
    return s


def evaluate(split: str, gates: list[str], variants: list[str]) -> dict:
    lab = labels_for(split)
    all_labels = load_labels(split)
    excluded = {l.item_id: l.status for l in all_labels if l.status != "judged"}
    res: dict = {"split": split, "generated": datetime.now(timezone.utc).isoformat(),
                 "labels": {"judge_model": JUDGE_MODEL, "rubric": RUBRIC_VERSION,
                            "n_judged": len(lab), "n_correct": int(sum(lab.values())),
                            "excluded": excluded},
                 "ece_binning": f"{M.ECE_BINS} equal-width bins on [0,1]",
                 "bootstrap": {"B": BOOT, "ci": "percentile 95%"}, "gates": {}, "paired": {}}
    aligned: dict[tuple[str, str], tuple[list[str], np.ndarray, np.ndarray]] = {}
    for g in gates:
        for v in variants:
            if not scores_path(split, g, v).exists():
                continue
            rows = [r for r in load_scores(split, g, v) if r.item_id in lab]
            ids = [r.item_id for r in rows]
            y = np.array([lab[i] for i in ids], int)
            p = np.array([r.p_correct for r in rows])
            lat = np.array([r.latency_ms for r in rows])
            costs = [r.cost_usd for r in rows if r.cost_usd is not None]
            entry = {
                "model": rows[0].model if rows else None,
                "n": len(rows), "missing": sorted(set(lab) - set(ids)),
                "raw": _block(y, p),
                "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))},
                "cost_per_1k_usd": 1000 * float(np.mean(costs)) if costs else None,
            }
            for name, pc in _calibrated(g, v, split, ids, p, y).items():
                entry[name] = _block(y, pc)
            res["gates"][f"{g}.{v}"] = entry
            aligned[(g, v)] = (ids, y, p)
    # Paired AUROC differences between every pair of gates within a variant (same items).
    for v in variants:
        keys = [k for k in aligned if k[1] == v and k[0] not in ("nogate", "oracle")]
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ia, ib = aligned[a], aligned[b]
                common = sorted(set(ia[0]) & set(ib[0]))
                if len(common) < 10:
                    continue
                pa = dict(zip(ia[0], ia[2]))
                pb = dict(zip(ib[0], ib[2]))
                y = np.array([lab[c] for c in common], int)
                d = M.paired_bootstrap_diff(y, [pa[c] for c in common], [pb[c] for c in common],
                                            B=BOOT)
                res["paired"][f"{a[0]} - {b[0]} ({v})"] = {**d, "n": len(common)}
    out = GATES_DIR / split / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    res["path"] = str(out)
    return res


# ------------------------------------------------------------------ table

def _fmt(x, ci=None, pct=False):
    if x is None:
        return "–"
    f = (lambda v: f"{v * 100:.0f}%") if pct else (lambda v: f"{v:.3f}")
    return f"{f(x)} [{f(ci[0])}, {f(ci[1])}]" if ci else f(x)


def results_table(res: dict) -> str:
    L = res["labels"]
    lines = [
        f"# Gate results — {res['split']}",
        "",
        f"Labels: {L['judge_model']} ({L['rubric']}); {L['n_judged']} judged items, "
        f"{L['n_correct']} correct ({L['n_correct'] / max(1, L['n_judged']):.0%}). "
        f"Excluded: {len(L['excluded'])}. ECE: {res['ece_binning']}. "
        f"Brackets: bootstrap 95% CI (B={res['bootstrap']['B']}).",
        "",
        "| gate | variant | n | AUROC | ECE raw | ECE Platt | Brier raw | Brier Platt | "
        "sel. acc @90% | @80% | @60% | p50 ms | $/1k |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, e in res["gates"].items():
        g, v = key.split(".")
        r, pl = e["raw"], e.get("platt")
        cells = [
            g, v, str(e["n"]),
            _fmt(r["auroc"], r["ci"]["auroc"]),
            _fmt(r["ece"]), _fmt(pl["ece"]) if pl else "–",
            _fmt(r["brier"]), _fmt(pl["brier"]) if pl else "–",
            _fmt(r["sel_acc@90"], r["ci"]["sel_acc@90"], pct=True),
            _fmt(r["sel_acc@80"], r["ci"]["sel_acc@80"], pct=True),
            _fmt(r["sel_acc@60"], r["ci"]["sel_acc@60"], pct=True),
            f"{e['latency_ms']['p50']:.0f}",
            "–" if e["cost_per_1k_usd"] is None else f"{e['cost_per_1k_usd']:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if res["paired"]:
        lines += ["", "Paired bootstrap AUROC differences (★ = 95% CI excludes 0):", ""]
        for k, d in res["paired"].items():
            star = " ★" if d["excludes_zero"] else ""
            diff = "–" if d["diff"] is None else f"{d['diff']:+.3f}"
            lines.append(f"- {k}: {diff} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]{star}")
    lines += ["", "Selective accuracy uses the raw score ordering (Platt is monotone, so it "
              "is the same). Calibrated columns are fit on dev only; on dev they are "
              "5-fold cross-fitted.", ""]
    return "\n".join(lines)
