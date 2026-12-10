"""Score live drafts with the verifier gate (paid) and compare it with Jev (free).

``plan`` lists drafted items whose verifier score is missing; ``run`` scores them under one
cap and merges into ``data/gates/<live key>/<verify gate>.post.jsonl`` (resumes; cached calls
are free). ``report`` reads only saved files: per half (tune / holdout) AUROC of Jev and the
verifier against *both* judges, then answer/escalate rules chosen on tune and read off
holdout. Scoring against both judges matters because the verifier model may also be a judge
(see ``gates/verify.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from mtg_gate.data import DATA_DIR
from mtg_gate.eval import live_eval as LE
from mtg_gate.eval import metrics as M
from mtg_gate.eval.threshold import outcome, pick_for_target
from mtg_gate.gates.base import load_scores, scores_path, write_scores
from mtg_gate.gates.verify import VERIFY_MODEL, VerifierGate, gate_name
from mtg_gate.llm import Budget
from mtg_gate.pipeline.record import PipelineRecord

HALVES_PATH = DATA_DIR / "live" / "ci_set.jsonl"
JEV_CUTOFF = 0.57


@dataclass
class VerifyTodo:
    recs: list[PipelineRecord]      # drafted records in scope
    todo: list[PipelineRecord]      # of those, not yet scored by this verifier


def _scores(k: str, gate: str) -> dict:
    return ({r.item_id: r for r in load_scores(k, gate, "post")}
            if scores_path(k, gate, "post").exists() else {})


def plan(prompt: str = LE.DEFAULT_PROMPT, model: str = VERIFY_MODEL,
         ids: list[str] | None = None, limit: int = 0) -> VerifyTodo:
    recs = [r for r in LE._records(prompt).values() if r.draft is not None]
    if ids:
        order = {i: n for n, i in enumerate(ids)}
        recs = sorted((r for r in recs if r.item_id in order), key=lambda r: order[r.item_id])
    if limit:
        recs = recs[:limit]
    done = _scores(LE.key(prompt), gate_name(model))
    return VerifyTodo(recs, [r for r in recs if r.item_id not in done])


def run(todo: VerifyTodo, cap: float, prompt: str = LE.DEFAULT_PROMPT,
        model: str = VERIFY_MODEL, effort: str = "medium", log=print) -> dict:
    from mtg_gate.gates.run import score_records
    k = LE.key(prompt)
    b = Budget(max_usd=cap, stage=f"verify:{k}")
    gate = VerifierGate(b, model=model, effort=effort)

    def progress(n, row):
        b.item_done(paid=not row.raw.get("cached"), remaining=len(todo.todo) - n)

    keep = _scores(k, gate.name)      # read first: score_records rewrites the file
    try:
        new = score_records(gate, todo.todo, k, "post", on_item=progress)
    finally:                          # also on a budget stop / error streak: keep old rows
        cur = _scores(k, gate.name)
        keep.update(cur)
        write_scores(list(keep.values()), k, gate.name, "post")
    log(f"  {gate.name}: {len(new)} scored ({b.summary()})")
    return {"spent": b.spent_usd, "n": len(new), "gate": gate.name}


# ------------------------------------------------------------------ free comparison

def halves() -> dict[str, str]:
    return {r["id"]: r["split"] for r in map(json.loads, HALVES_PATH.open())}


def _labels(k: str, model: str) -> dict[str, int]:
    from mtg_gate.eval.labels import labels_path, load_labels
    if not labels_path(k, model).exists():
        return {}
    return {l.item_id: int(l.correct) for l in load_labels(k, model) if l.status == "judged"}


def report(prompt: str = LE.DEFAULT_PROMPT, model: str = VERIFY_MODEL) -> str:
    from mtg_gate.eval.labels import JUDGE_MODEL, SECOND_JUDGE_MODEL
    k, g = LE.key(prompt), gate_name(model)
    jev = {i: r.p_correct for i, r in _scores(k, "jev").items()}
    ver = {i: r.p_correct for i, r in _scores(k, g).items()}
    half = halves()
    judges = {"opus judge": _labels(k, JUDGE_MODEL), "deepseek judge": _labels(k, SECOND_JUDGE_MODEL)}
    out = [f"Verifier {g} vs Jev on {k}: {len(ver)} items verified."]
    f = lambda x: "—" if x is None else f"{x:.3f}"
    for jn, lab in judges.items():
        for part in ("tune", "holdout"):
            ids = sorted(i for i in ver if i in jev and i in lab and half.get(i) == part)
            if not ids:
                continue
            y = np.array([lab[i] for i in ids])
            pj, pv = np.array([jev[i] for i in ids]), np.array([ver[i] for i in ids])
            out.append(f"  {jn:15s} {part:8s} n={len(ids):3d} wrong={int((y == 0).sum()):3d}  "
                       f"AUROC jev {f(M.auroc(y, pj))}  verifier {f(M.auroc(y, pv))}  "
                       f"mean(jev,verifier) {f(M.auroc(y, (pj + pv) / 2))}")
    lab = judges["opus judge"]
    sets = {p: sorted(i for i in ver if i in jev and i in lab and half.get(i) == p)
            for p in ("tune", "holdout")}
    if len(sets["tune"]) >= 20 and sets["holdout"]:
        out.append("  Rules chosen on tune, read off holdout (opus judge labels):")
        arr = {p: (np.array([lab[i] for i in s]), np.array([jev[i] for i in s]),
                   np.array([ver[i] for i in s])) for p, s in sets.items()}
        (yt, jt, vt), (yh, jh, vh) = arr["tune"], arr["holdout"]
        rules = [("jev >= 0.57", lambda j, v: j >= JEV_CUTOFF)]
        for tg in (0.85, 0.90):
            t = pick_for_target(yt, vt, tg)
            if t is not None:
                rules.append((f"verifier >= {t:.2f} (≥{tg:.0%} on tune)",
                              lambda j, v, t=t: v >= t))
            keep = jt >= JEV_CUTOFF
            t2 = pick_for_target(yt[keep], vt[keep], tg)
            if t2 is not None:
                rules.append((f"jev >= 0.57 and verifier >= {t2:.2f} (≥{tg:.0%})",
                              lambda j, v, t=t2: (j >= JEV_CUTOFF) & (v >= t)))
        for name, rule in rules:
            o = outcome(yh, rule(jh, vh).astype(float), 0.5)
            acc = "—" if o["answered_accuracy"] is None else f"{o['answered_accuracy']:.1%}"
            out.append(f"    {name:42s} answered {o['coverage']:.0%}  accuracy {acc}  "
                       f"wrong shipped {o['errors_answered']}/{o['n_errors']}  "
                       f"right escalated {o['correct_escalated']}")
    return "\n".join(out)
