"""Robustness perturbations/analysis and report helpers — offline, no cost."""

import numpy as np
import pytest

from mtg_gate import llm
from mtg_gate.eval import report as RP
from mtg_gate.eval import robustness as RB
from mtg_gate.gates import base as B
from mtg_gate.gates.base import ScoreRow
from mtg_gate.llm import Budget
from mtg_gate.pipeline.record import CardEvidence, DraftAnswer, PipelineRecord, RuleEvidence

POOL = [{"rule_id": f"{s}{i:02d}.1", "text": f"rule {s}{i}", "kind": "rule"}
        for s in "1234567" for i in range(10)]


def _rec(i=0):
    return PipelineRecord(
        item_id=f"it{i}", question="Can I respond to a triggered ability?",
        cards=[CardEvidence("A", "Creature", "a", [], "A", 100.0),
               CardEvidence("B", "Instant", "b", [], "B", 95.0)],
        rules=[RuleEvidence("603.2", "trig", "bm25", 0.3), RuleEvidence("608.1", "res", "emb", 0.2)],
        draft=DraftAnswer("Yes", "because", ["603.2"], [True]), held_out={})


def test_reorder_reverses_evidence_only():
    r = _rec()
    p = RB.reorder(r)
    assert [c.name for c in p.cards] == ["B", "A"] and [x.rule_id for x in p.rules] == ["608.1", "603.2"]
    assert p.question == r.question and p.draft == r.draft
    assert [c.name for c in r.cards] == ["A", "B"]                 # original untouched


def test_distractor_is_seeded_and_from_unrelated_sections():
    r = _rec()
    a, b = RB.distractor(r, POOL), RB.distractor(r, POOL)
    added = [x for x in a.rules if x.via == "distractor"]
    assert len(added) == RB.N_DISTRACTORS and a.rules == b.rules   # deterministic per item
    assert all(x.rule_id[0] != "6" for x in added)                 # evidence is all section 6
    assert {x.rule_id for x in a.rules} >= {"603.2", "608.1"}
    assert RB.distractor(_rec(1), POOL).rules != a.rules           # differs across items


def test_paraphrase_uses_cache_and_keeps_draft(tmp_path, monkeypatch):
    calls = []

    def fake(**kw):
        calls.append(kw)
        return {"data": {"question": "  Is responding to a trigger allowed?  "}, "meta": {},
                "cached": False}
    monkeypatch.setattr(RB, "structured_call", fake)
    b = Budget(max_usd=1, ledger_path=tmp_path / "l.jsonl")
    p = RB.paraphrase(_rec(), b)
    assert p.question == "Is responding to a trigger allowed?" and p.draft == _rec().draft
    assert p.meta["paraphrase_of"] == _rec().question
    assert calls[0]["model"] == RB.PARA_MODEL and "Do not answer" in calls[0]["system"]


def test_paraphrase_skip_drops_item(tmp_path, monkeypatch):
    def skip(**kw):
        raise llm.Refused("refused", {"request_id": "x"}, cached=False)
    monkeypatch.setattr(RB, "structured_call", skip)
    b = Budget(max_usd=1, ledger_path=tmp_path / "l.jsonl")
    assert RB.perturb_all([_rec(0), _rec(1)], "paraphrase", budget=b) == []


def test_compare_measures_shift_flips_and_auroc():
    rng = np.random.default_rng(0)
    n = 80
    y = rng.random(n) < 0.8
    p = np.clip(0.5 * y + 0.4 * rng.random(n), 0, 1)
    labels = {f"i{k}": bool(y[k]) for k in range(n)}
    orig = [ScoreRow(f"i{k}", "g", "post", float(p[k]), 1, 0, "m") for k in range(n)]
    same = RB.compare(orig, orig, labels, threshold=0.5)
    assert same["mean_abs_delta"] == 0 and same["flip_rate"] == 0
    assert same["auroc_change"]["diff"] == pytest.approx(0)
    noisy = [ScoreRow(r.item_id, "g", "post", float(1 - r.p_correct), 1, 0, "m") for r in orig]
    c = RB.compare(orig, noisy, labels, threshold=0.5)
    assert c["auroc_perturbed"] == pytest.approx(1 - c["auroc_orig"])
    assert c["auroc_change"]["excludes_zero"] and c["flip_rate"] > 0.5
    assert RB.compare(orig[:5], orig[:5], labels, 0.5) is None      # too few items


def test_renamed_gate_writes_robust_score_file(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "GATES_DIR", tmp_path)
    from mtg_gate.gates import run as R
    monkeypatch.setattr(R, "GATES_DIR", tmp_path)

    class G:
        name, model = "crossenc", "m"

        def score(self, rec):
            return B.GateResult(0.6, 1.0, 0.0, {"cached": True})
    R.score_records(RB.Renamed(G(), RB.robust_gate_name("crossenc", "reorder")),
                    [_rec()], "test", "post")
    assert (tmp_path / "test" / "robust" / "crossenc.reorder.post.jsonl").exists()


def test_report_paired_lookup_flips_sign():
    res = {"paired": {"random - jev (post)": {"diff": -0.3, "ci": [-0.5, -0.1], "excludes_zero": True}}}
    d = RP.paired(res, "jev", "random", "post")
    assert d["diff"] == pytest.approx(0.3) and d["ci"] == [0.1, 0.5]
    assert RP.paired(res, "random", "jev", "post")["diff"] == -0.3
    assert RP.paired(res, "jev", "crossenc", "post") is None


def test_report_confidence_direction():
    low = {"base_accuracy": 0.93, "reliability": [{"n": 10, "mean_p": 0.8}, {"n": 10, "mean_p": 0.82}]}
    high = {"base_accuracy": 0.70, "reliability": [{"n": 5, "mean_p": 0.9}, {"n": 0, "mean_p": 0.0}]}
    assert RP.mean_p(low) == pytest.approx(0.81)
    assert RP.conf_word(low).startswith("under") and RP.conf_word(high).startswith("over")
