"""Robustness perturbations/analysis and report helpers — offline, no cost."""

import json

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


# ------------------------------------------------------------------ operating points

from mtg_gate.eval import threshold as TH


def test_outcome_counts():
    y = np.array([1, 1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.3, 0.2, 0.85])
    o = TH.outcome(y, p, 0.5)
    assert o["coverage"] == pytest.approx(0.6) and o["answered_accuracy"] == pytest.approx(2 / 3)
    assert (o["errors_caught"], o["errors_answered"], o["correct_escalated"]) == (1, 1, 1)


def test_pick_for_target_maximizes_coverage():
    y = np.array([0, 1, 0, 1, 1, 1, 1, 1, 1, 1])
    p = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95])
    t = TH.pick_for_target(y, p, 0.9)
    assert t == pytest.approx(0.4)                      # first cut-off with 100% answered acc
    assert TH.pick_for_target(y, p, 0.8) == pytest.approx(0.1)   # 8/10 already
    assert TH.pick_for_target(np.zeros(3, int), p[:3], 0.5) is None
    assert TH.pick_for_budget(p, 0.2) == pytest.approx(0.3)      # escalates the lowest 2


def test_find_point_and_config(tmp_path, monkeypatch):
    monkeypatch.setattr(TH, "CONFIG_DIR", tmp_path)
    res = {"gate": "jev", "model": "jev-1.14.0", "variant": "post", "generated": "2026-11-21T00",
           "platt": {"a": 1.0, "b": 0.0, "on_logit": True},
           "points": [{"kind": "target", "target": 0.98, "threshold": 0.71, "calibrated_cutoff": 0.889,
                       "rule": "answered accuracy ≥ 98% on dev",
                       "test": {"coverage": .79, "answered_accuracy": .994, "errors_caught": 13,
                                "n_errors": 14, "correct_escalated": 31}},
                      {"kind": "budget", "budget": 0.10, "threshold": 0.57, "calibrated_cutoff": 0.69,
                       "rule": "escalate ~10% of dev",
                       "test": {"coverage": .89, "answered_accuracy": .984, "errors_caught": 11,
                                "n_errors": 14, "correct_escalated": 11}}]}
    assert TH.find_point(res, "budget:0.10")["threshold"] == 0.57
    with pytest.raises(KeyError, match="target:0.98"):
        TH.find_point(res, "target:0.50")
    cfg = json.loads(TH.write_config(res, "target:0.98").read_text())
    assert cfg["threshold"] == 0.71 and cfg["model"] == "jev-1.14.0"
    assert cfg["operating_point"] == "target:0.98" and cfg["fit_on"] == "dev split only"


def test_live_section_skipped_without_files_and_rendered_with_them(tmp_path, monkeypatch):
    from mtg_gate.eval import live_verify as LV
    monkeypatch.setattr(LV, "HALVES_PATH", tmp_path / "missing.jsonl")
    assert RP.live_summary() is None          # the report still builds without live data

    def J(acc):
        g = {"coverage": 0.8, "accuracy": acc, "errors_answered": 7}
        return {"tune": {"n": 104, "n_errors": 25, "base_accuracy": 0.76,
                         "auroc_jev": 0.72, "auroc_verifier": 0.88},
                "holdout": {"n": 112, "n_errors": 20, "base_accuracy": 0.82,
                            "auroc_jev": 0.64, "auroc_verifier": 0.89,
                            "jev": {**g, "coverage": 0.87, "accuracy": 0.856},
                            "verifier": {**g, "accuracy": acc},
                            "jev_matched_accuracy": 0.85, "gain": 0.066,
                            "gain_ci": [0.023, 0.118]}}
    L = {"n": 217, "n_tune": 104, "n_holdout": 113, "jev_cut": 0.57, "ver_cut": 0.85,
         "judges": {"DeepSeek judge": J(0.922), "Opus judge": J(0.933)}}
    lead, sec = RP.live_lines(L)
    text = "\n".join(lead + sec)
    assert "winner changes" in lead[0] and "92%" in lead[0] and "config/verify_gate.json" in lead[0]
    assert "| DeepSeek judge | Opus verifier ≥ 0.85 | 80% | 92% | 7/20 |" in text
    assert "[+2.3, +11.8]" in text and "76%–82% correct" in text
