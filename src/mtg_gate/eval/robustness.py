"""Robustness check (spec §8): perturb the gate's input and measure how far p_correct moves.

Three perturbations, applied to a copy of each pipeline record (the draft answer and the
correctness label are unchanged, so a perfectly robust gate gives the same score):

* ``reorder``    — evidence in reverse order (cards and rules reversed).
* ``distractor`` — three irrelevant Comprehensive Rules inserted at seeded positions. They are
  drawn from top-level CR sections that none of the record's evidence comes from.
* ``paraphrase`` — the question reworded by an LLM told to keep every card name, number and
  game-state detail. Paraphrases are cached and written to ``robust/paraphrases.jsonl`` so
  they can be read.

Perturbed scores go to ``data/gates/<split>/robust/<gate>.<perturbation>.<variant>.jsonl``.
The summary compares each with the unperturbed score file for the same gate and variant:
mean |Δp| (bootstrap CI), 95th-percentile |Δp|, decision-flip rate at the dev threshold that
answers 80% of dev items, and the AUROC change (paired bootstrap).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace

import numpy as np

from mtg_gate.data import DATA_DIR
from mtg_gate.eval import metrics as M
from mtg_gate.gates.base import GATES_DIR, ScoreRow, load_scores, scores_path
from mtg_gate.llm import DEFAULT_MODEL, Budget, Skipped, cache_path, structured_call
from mtg_gate.pipeline.record import PipelineRecord, RuleEvidence

PERTURBATIONS = ("reorder", "distractor", "paraphrase")
N_DISTRACTORS = 3
FLIP_COVERAGE = 0.8
BOOT = 2000
SEED = 20261121

PARA_MODEL = DEFAULT_MODEL
PARA_EFFORT = "low"
PARA_MAX_TOKENS = 4000
PARA_SYSTEM = (
    "You reword Magic: The Gathering rules questions. Rewrite the question in different "
    "words and sentence structure while keeping its meaning exactly: keep every card name, "
    "number, zone, controller, timing and game-state detail, and keep what is being asked. "
    "Do not answer it, add hints, or drop any detail.")
PARA_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}},
               "required": ["question"], "additionalProperties": False}


def robust_gate_name(gate: str, perturbation: str) -> str:
    return f"robust/{gate}.{perturbation}"


def _rng(item_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{SEED}:{item_id}".encode()).hexdigest()[:16], 16))


# ------------------------------------------------------------------ perturbations

def reorder(rec: PipelineRecord) -> PipelineRecord:
    return replace(rec, cards=list(reversed(rec.cards)), rules=list(reversed(rec.rules)))


def load_rule_pool() -> list[dict]:
    path = DATA_DIR / "processed" / "rules.jsonl"
    return [r for r in map(json.loads, path.open()) if r["kind"] == "rule"]


def distractor(rec: PipelineRecord, pool: list[dict]) -> PipelineRecord:
    used = {r.rule_id[0] for r in rec.rules}
    cands = [r for r in pool if r["rule_id"][0] not in used]
    rng = _rng(rec.item_id)
    rules = list(rec.rules)
    for r in rng.sample(cands, N_DISTRACTORS):
        rules.insert(rng.randint(0, len(rules)), RuleEvidence(r["rule_id"], r["text"], "distractor", 0.0))
    return replace(rec, rules=rules)


def _para_call(question: str) -> dict:
    return {"system": PARA_SYSTEM, "user": f"QUESTION:\n{question}", "schema": PARA_SCHEMA,
            "model": PARA_MODEL, "effort": PARA_EFFORT, "max_tokens": PARA_MAX_TOKENS}


def paraphrase_cached(question: str) -> bool:
    return cache_path(**_para_call(question)).exists()


def paraphrase(rec: PipelineRecord, budget: Budget) -> PipelineRecord | None:
    """Reworded copy, or None when the call was skipped (refused/truncated/malformed)."""
    try:
        out = structured_call(**_para_call(rec.question), budget=budget, est_output_tokens=400)
    except Skipped:
        return None
    q = out["data"]["question"].strip()
    return replace(rec, question=q, meta={**rec.meta, "paraphrase_of": rec.question})


def perturb_all(recs: list[PipelineRecord], perturbation: str, budget: Budget | None = None,
                pool: list[dict] | None = None) -> list[PipelineRecord]:
    if perturbation == "reorder":
        return [reorder(r) for r in recs]
    if perturbation == "distractor":
        pool = pool or load_rule_pool()
        return [distractor(r, pool) for r in recs]
    if perturbation == "paraphrase":
        out = []
        for r in recs:
            p = paraphrase(r, budget)
            if p is not None:
                out.append(p)
        return out
    raise ValueError(f"unknown perturbation {perturbation!r}")


def write_paraphrases(split: str, recs: list[PipelineRecord]) -> None:
    p = GATES_DIR / split / "robust" / "paraphrases.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps({"item_id": r.item_id, "original": r.meta["paraphrase_of"],
                                     "paraphrase": r.question}, ensure_ascii=False) + "\n"
                         for r in recs))


class Renamed:
    """Wraps a gate so its scores land in the robust/ score files."""

    def __init__(self, gate, name: str):
        self._gate, self.name = gate, name

    def score(self, rec):
        return self._gate.score(rec)

    def __getattr__(self, k):
        return getattr(self._gate, k)


# ------------------------------------------------------------------ analysis

def _dev_threshold(gate: str, variant: str, coverage: float = FLIP_COVERAGE) -> float | None:
    """Raw-score threshold that answers `coverage` of dev items."""
    if not scores_path("dev", gate, variant).exists():
        return None
    p = np.array([s.p_correct for s in load_scores("dev", gate, variant)])
    return float(np.quantile(p, 1 - coverage))


def _mean_ci(x: np.ndarray, B: int = BOOT, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def compare(orig: list[ScoreRow], pert: list[ScoreRow], labels: dict[str, bool],
            threshold: float | None) -> dict | None:
    po = {r.item_id: r.p_correct for r in orig}
    pp = {r.item_id: r.p_correct for r in pert}
    ids = sorted(set(po) & set(pp) & set(labels))
    if len(ids) < 10:
        return None
    a, b = np.array([po[i] for i in ids]), np.array([pp[i] for i in ids])
    y = np.array([labels[i] for i in ids], int)
    d = np.abs(b - a)
    out = {"n": len(ids), "mean_abs_delta": float(d.mean()), "mean_abs_delta_ci": _mean_ci(d),
           "p95_abs_delta": float(np.percentile(d, 95)), "mean_delta": float((b - a).mean()),
           "auroc_orig": M.auroc(y, a), "auroc_perturbed": M.auroc(y, b),
           "auroc_change": M.paired_bootstrap_diff(y, b, a, B=BOOT),
           "threshold": threshold}
    if threshold is not None:
        out["flip_rate"] = float(np.mean((a >= threshold) != (b >= threshold)))
    return out


def summarize(split: str, gates: list[str], perturbations: list[str], variants: list[str],
              labels: dict[str, bool]) -> dict:
    res = {"split": split, "flip_coverage": FLIP_COVERAGE, "n_distractors": N_DISTRACTORS,
           "paraphrase_model": PARA_MODEL, "results": {}}
    for g in gates:
        for v in variants:
            if not scores_path(split, g, v).exists():
                continue
            orig = load_scores(split, g, v)
            thr = _dev_threshold(g, v)
            for pt in perturbations:
                path = scores_path(split, robust_gate_name(g, pt), v)
                if not path.exists():
                    continue
                c = compare(orig, load_scores(split, robust_gate_name(g, pt), v), labels, thr)
                if c:
                    res["results"][f"{g}.{v}.{pt}"] = c
    out = GATES_DIR / split / "robustness.json"
    out.write_text(json.dumps(res, indent=2))
    res["path"] = str(out)
    return res
