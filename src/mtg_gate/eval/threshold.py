"""Operating points for a deployed gate: where to set the answer/escalate cut-off.

Rule: answer when the gate's raw score is at least ``t``; otherwise escalate. ``t`` is
chosen on **dev only**, two ways:

* **accuracy target** — the lowest ``t`` (most questions answered) whose answered questions
  on dev are at least ``target`` correct;
* **escalation budget** — the ``t`` that escalates a fixed share of dev questions.

Each choice is then applied unchanged to **test** and reported with bootstrap CIs:
coverage, accuracy of answered questions, errors caught, and correct answers escalated
needlessly. Because dev has few errors, the chosen ``t`` itself is uncertain; a dev
bootstrap shows how far it moves. The Platt calibrator fit on dev turns ``t`` into a
probability, which is the number to show a user or log.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mtg_gate.eval import metrics as M
from mtg_gate.gates.base import GATES_DIR, load_scores

TARGETS = (0.95, 0.97, 0.98, 0.99)
BUDGETS = (0.05, 0.10, 0.20)
BOOT = 2000
CONFIG_DIR = Path("config")


def _yp(split: str, gate: str, variant: str):
    from mtg_gate.gates.run import labels_for
    lab = labels_for(split)
    rows = [r for r in load_scores(split, gate, variant) if r.item_id in lab]
    return (np.array([lab[r.item_id] for r in rows], int), np.array([r.p_correct for r in rows]),
            rows[0].model if rows else None)


def outcome(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    ans = p >= t
    n_err = int((y == 0).sum())
    return {"coverage": float(ans.mean()),
            "answered_accuracy": float(y[ans].mean()) if ans.any() else None,
            "n_answered": int(ans.sum()), "n_escalated": int((~ans).sum()),
            "errors_caught": int(((y == 0) & ~ans).sum()), "n_errors": n_err,
            "errors_answered": int(((y == 0) & ans).sum()),
            "correct_escalated": int(((y == 1) & ~ans).sum())}


def pick_for_target(y: np.ndarray, p: np.ndarray, target: float) -> float | None:
    """Lowest threshold (max coverage) whose answered accuracy is >= target."""
    for t in np.unique(p):                      # ascending: most coverage first
        a = y[p >= t]
        if len(a) and a.mean() >= target:
            return float(t)
    return None


def pick_for_budget(p: np.ndarray, escalate: float) -> float:
    """Threshold that escalates about `escalate` of items (ties are answered)."""
    return float(np.quantile(p, escalate, method="higher"))


def _boot_outcome(y, p, t, B=BOOT, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    cov, acc, caught = [], [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        o = outcome(y[i], p[i], t)
        cov.append(o["coverage"])
        if o["answered_accuracy"] is not None:
            acc.append(o["answered_accuracy"])
        if o["n_errors"]:
            caught.append(o["errors_caught"] / o["n_errors"])
    pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"coverage": pc(cov), "answered_accuracy": pc(acc), "error_catch_rate": pc(caught)}


def threshold_spread(y, p, target, B=BOOT, seed=0) -> dict:
    """How much the dev-chosen threshold moves when dev is resampled."""
    rng = np.random.default_rng(seed)
    ts = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        t = pick_for_target(y[i], p[i], target)
        if t is not None:
            ts.append(t)
    return {"p10": float(np.percentile(ts, 10)), "median": float(np.median(ts)),
            "p90": float(np.percentile(ts, 90)), "found_in": len(ts) / B}


def operating_points(gate: str = "jev", variant: str = "post", targets=TARGETS,
                     budgets=BUDGETS) -> dict:
    yd, pd, model = _yp("dev", gate, variant)
    yt, pt, _ = _yp("test", gate, variant)
    platt = M.Platt().fit(pd, yd)
    cal = lambda t: float(platt.predict(np.array([t]))[0])
    pts = []
    for tg in targets:
        t = pick_for_target(yd, pd, tg)
        if t is None:
            pts.append({"rule": f"answered accuracy ≥ {tg:.0%} on dev", "target": tg, "threshold": None})
            continue
        pts.append({"rule": f"answered accuracy ≥ {tg:.0%} on dev", "kind": "target", "target": tg,
                    "threshold": t, "calibrated_cutoff": cal(t),
                    "dev": outcome(yd, pd, t), "test": outcome(yt, pt, t),
                    "test_ci": _boot_outcome(yt, pt, t),
                    "threshold_spread": threshold_spread(yd, pd, tg)})
    for b in budgets:
        t = pick_for_budget(pd, b)
        pts.append({"rule": f"escalate ~{b:.0%} of dev", "kind": "budget", "budget": b,
                    "threshold": t, "calibrated_cutoff": cal(t),
                    "dev": outcome(yd, pd, t), "test": outcome(yt, pt, t),
                    "test_ci": _boot_outcome(yt, pt, t)})
    res = {"gate": gate, "variant": variant, "model": model,
           "generated": datetime.now(timezone.utc).isoformat(),
           "platt": platt.params(), "n_dev": len(yd), "n_test": len(yt),
           "dev_base_accuracy": float(yd.mean()), "test_base_accuracy": float(yt.mean()),
           "points": pts}
    out = GATES_DIR / "operating_points.json"
    out.write_text(json.dumps(res, indent=2))
    res["path"] = str(out)
    return res


def point_key(p: dict) -> str:
    return f"target:{p['target']:.2f}" if p.get("kind") == "target" else f"budget:{p['budget']:.2f}"


def find_point(res: dict, key: str) -> dict:
    """`target:0.98` or `budget:0.10` -> that operating point."""
    kind, val = key.split(":")
    for x in res["points"]:
        if x.get("kind") == kind and abs(x[kind] - float(val)) < 1e-9 and x["threshold"] is not None:
            return x
    raise KeyError(f"no operating point {key!r}; choose from "
                   f"{[point_key(x) for x in res['points'] if x.get('threshold') is not None]}")


def table(res: dict) -> str:
    """Markdown table of every operating point (dev choice -> test outcome)."""
    hdr = ["rule (chosen on dev)", "raw cut-off", "calibrated P", "test: answered",
           "test: accuracy of answered", "wrong answers caught", "correct answers escalated"]
    rows = []
    for p in res["points"]:
        if p["threshold"] is None:
            rows.append([p["rule"], "not reachable on dev"] + [""] * 5)
            continue
        t, c = p["test"], p["test_ci"]
        rows.append([p["rule"], f"{p['threshold']:.2f}", f"{p['calibrated_cutoff']:.2f}",
                     f"{t['coverage']:.0%} [{c['coverage'][0]:.0%}, {c['coverage'][1]:.0%}]",
                     f"{t['answered_accuracy']:.1%} [{c['answered_accuracy'][0]:.1%}, "
                     f"{c['answered_accuracy'][1]:.1%}]",
                     f"{t['errors_caught']}/{t['n_errors']}", str(t["correct_escalated"])])
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def write_config(res: dict, key: str) -> Path:
    """The deployable setting: model, variant, threshold, calibrator. Tracked in git."""
    p = find_point(res, key)
    cfg = {"gate": res["gate"], "model": res["model"], "variant": res["variant"],
           "rule": "answer if raw p_correct >= threshold, else escalate",
           "threshold": p["threshold"], "calibrated_cutoff": round(p["calibrated_cutoff"], 4),
           "platt": res["platt"], "chosen_for": p["rule"],
           "expected_on_test": {k: p["test"][k] for k in ("coverage", "answered_accuracy",
                                                           "errors_caught", "n_errors",
                                                           "correct_escalated")},
           "operating_point": point_key(p),
           "fit_on": "dev split only", "created": res["generated"][:10]}
    CONFIG_DIR.mkdir(exist_ok=True)
    path = CONFIG_DIR / f"{res['gate']}_gate.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return path
