"""Deployed gate: decisions, fail-safes, logging and review summary — offline, no cost."""

import json

import numpy as np
import pytest

from mtg_gate import deploy as D
from mtg_gate.eval.metrics import Platt
from mtg_gate.gates.base import GateError, GateResult
from mtg_gate.pipeline.record import DraftAnswer, PipelineRecord

CFG = {"gate": "jev", "model": "jev-1.14.0", "variant": "post", "threshold": 0.57,
       "platt": {"a": 2.0, "b": 0.2, "on_logit": True}, "operating_point": "budget:0.10"}


def _rec(i="it0", draft=True):
    return PipelineRecord(i, "Q?", [], [], DraftAnswer("Yes", "because", [], []) if draft else None, {})


class FakeGate:
    name, model = "jev", "jev-1.14.0"

    def __init__(self, p=0.8, returned="jev-1.14.0", fail=False):
        self.p, self.returned, self.fail, self.calls = p, returned, fail, 0

    def score(self, rec):
        self.calls += 1
        if self.fail:
            raise GateError("boom")
        return GateResult(self.p, 1.0, 0.0001, {"model": self.returned, "cached": False})


def test_calibrate_matches_platt_predict():
    rng = np.random.default_rng(0)
    s = rng.random(200)
    y = (rng.random(200) < s).astype(int)
    pl = Platt().fit(s, y)
    for p in (0.05, 0.57, 0.9):
        assert D.calibrate(p, pl.params()) == pytest.approx(pl.predict(np.array([p]))[0], abs=1e-9)
    assert D.calibrate(0.3, {"const": 0.9}) == 0.9


def test_decide_uses_raw_cutoff_inclusive():
    dg = D.DeployedGate(CFG, FakeGate(p=0.57))
    d = dg.decide(_rec())
    assert d["decision"] == "answer" and d["p_raw"] == 0.57
    assert d["p_calibrated"] == pytest.approx(D.calibrate(0.57, CFG["platt"]), abs=1e-4)
    d = D.DeployedGate(CFG, FakeGate(p=0.56)).decide(_rec())
    assert d["decision"] == "escalate" and d["needs_review"] and d["reason"] == "score below cut-off"


def test_fail_safes_escalate():
    g = FakeGate()
    d = D.DeployedGate(CFG, g).decide(_rec(draft=False))
    assert d["decision"] == "escalate" and "no draft" in d["reason"] and g.calls == 0
    d = D.DeployedGate(CFG, FakeGate(fail=True)).decide(_rec())
    assert d["decision"] == "escalate" and d["reason"].startswith("gate error")
    d = D.DeployedGate(CFG, FakeGate(p=0.99, returned="jev-1.15.0")).decide(_rec())
    assert d["decision"] == "escalate" and "jev-1.15.0" in d["reason"]


def test_config_model_must_match_gate():
    g = FakeGate()
    g.model = "jev-latest"
    with pytest.raises(ValueError, match="fit on"):
        D.DeployedGate(CFG, g)


def test_spot_check_is_deterministic_and_near_rate():
    ids = [f"q{i}" for i in range(20000)]
    flags = [D.spot_check(i) for i in ids]
    assert flags == [D.spot_check(i) for i in ids]
    assert 0.015 < np.mean(flags) < 0.025
    dg = D.DeployedGate(CFG, FakeGate(p=0.99), spot_rate=1.0)
    d = dg.decide(_rec())
    assert d["decision"] == "answer" and d["spot_check"] and d["needs_review"]


def test_log_reviews_and_summary(tmp_path):
    log, rev = tmp_path / "log.jsonl", tmp_path / "rev.jsonl"
    hi, lo = D.DeployedGate(CFG, FakeGate(p=0.9), spot_rate=1.0), D.DeployedGate(CFG, FakeGate(p=0.2))
    D.log_decision(lo.decide(_rec("a")), log)          # escalated, draft really wrong
    D.log_decision(lo.decide(_rec("b")), log)          # escalated, draft fine
    D.log_decision(hi.decide(_rec("c")), log)          # answered + spot check, wrong (a leak)
    D.log_decision(lo.decide(_rec("d")), log)          # escalated, not reviewed yet
    D.log_decision(hi.decide(_rec("d")), log)          # re-gated: latest decision wins
    D.record_review("a", "n", path=rev, log=log)
    D.record_review("b", "y", path=rev, log=log)
    D.record_review("c", "N", "wrong layer", path=rev, log=log)
    with pytest.raises(KeyError):
        D.record_review("zzz", "y", path=rev, log=log)
    with pytest.raises(ValueError):
        D.record_review("a", "maybe", path=rev, log=log)
    s = D.summarize(log, rev)
    assert (s["n_decisions"], s["n_answered"], s["n_escalated"]) == (4, 2, 2)
    assert s["escalations_reviewed"] == {"reviewed": 2, "wrong": 1, "correct": 1, "cant_tell": 0}
    assert s["spot_checks_reviewed"]["wrong"] == 1 and s["n_spot_checks"] == 2
    assert s["leak_rate"] == 1.0                          # 1 of 1 reviewed spot checks
    assert s["pending_review"] == ["d"]
    assert s["known_leaks"] == [] and s["other_answered_reviewed"]["reviewed"] == 0
    labels = {l["item_id"]: l for l in s["new_labels"]}
    assert labels["c"]["draft_correct"] is False and labels["c"]["notes"] == "wrong layer"
    assert set(labels) == {"a", "b", "c"}


def test_real_config_loads_with_pinned_model():
    """The default config is the Opus verifier; the Jev config still loads for comparison."""
    from mtg_gate.gates.jev import JevGate
    from mtg_gate.gates.verify import VerifierGate
    cfg = json.loads(D.CONFIG_PATH.read_text())
    dg = D.DeployedGate.load(budget=None)
    assert isinstance(dg.gate, VerifierGate) and cfg["gate"] == "verify-opus-5-5"
    assert dg.gate.model == cfg["model"] == "claude-opus-5-5" and dg.gate.effort == cfg["effort"]
    assert cfg["threshold"] == 0.85 and cfg["draft_prompt"] == "v2"
    assert len(dg.config_sha) == 12
    jcfg = json.loads(D.JEV_CONFIG_PATH.read_text())
    jg = D.DeployedGate.load(budget=None, path=D.JEV_CONFIG_PATH)
    assert isinstance(jg.gate, JevGate) and jg.gate.variant == jcfg["variant"]


def test_unknown_gate_in_config_is_refused():
    with pytest.raises(ValueError, match="unknown gate"):
        D.make_gate({**CFG, "gate": "logprob"}, None)


VCFG = {"gate": "verify-opus-5-5", "model": "claude-opus-5-5", "effort": "medium",
        "variant": "post", "threshold": 0.85, "platt": None, "operating_point": "target:0.90"}


class FakeVerifier:
    name, model = "verify-opus-5-5", "claude-opus-5-5"

    def __init__(self, p, verdict="correct", returned="claude-opus-5-5"):
        self.p, self.verdict, self.returned = p, verdict, returned

    def score(self, rec):
        return GateResult(self.p, 1.0, 0.02, {"model": self.returned, "cached": False,
                                              "draft_verdict": self.verdict,
                                              "own_conclusion": "No, it doesn't."})


def test_verifier_gate_decides_on_raw_score_and_logs_its_verdict():
    d = D.DeployedGate(VCFG, FakeVerifier(0.85)).decide(_rec())
    assert d["decision"] == "answer" and d["p_calibrated"] == 0.85  # no calibrator: shown as is
    d = D.DeployedGate(VCFG, FakeVerifier(0.84, "incorrect")).decide(_rec())
    assert d["decision"] == "escalate" and d["reason"] == "score below cut-off"
    assert d["verifier_verdict"] == "incorrect" and d["verifier_conclusion"] == "No, it doesn't."
    assert d["cost_usd"] == 0.02
    # a different Opus snapshot answering is a fail-safe escalation, as with Jev
    d = D.DeployedGate(VCFG, FakeVerifier(0.99, returned="claude-opus-5-6")).decide(_rec())
    assert d["decision"] == "escalate" and "provider answered" in d["reason"]


def test_gate_cost_stage():
    assert D.cost_stage(VCFG) == "verify" and D.cost_stage(CFG) == ""


def test_cached_score_logs_zero_cost():
    class Cached(FakeGate):
        def score(self, rec):
            return GateResult(0.9, 1.0, 0.0002, {"model": "jev-1.14.0", "cached": True})
    assert D.DeployedGate(CFG, Cached()).decide(_rec())["cost_usd"] == 0.0
    assert D.DeployedGate(CFG, FakeGate()).decide(_rec())["cost_usd"] == 0.0001


def test_noticed_leak_listed_but_not_in_rate(tmp_path):
    log, rev = tmp_path / "log.jsonl", tmp_path / "rev.jsonl"
    D.log_decision(D.DeployedGate(CFG, FakeGate(p=0.66), spot_rate=0.0).decide(_rec("q")), log)
    D.record_review("q", "n", path=rev, log=log)
    s = D.summarize(log, rev)
    assert s["known_leaks"] == ["q"] and s["other_answered_reviewed"]["wrong"] == 1
    assert s["leak_rate"] is None and len(s["new_labels"]) == 1


def test_load_questions(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text('{"id": "live:a", "question": " Can I? ", "cards": ["Shock", " "], "topic": "t", '
                 '"reference": "No."}\n\n{"question": "Other?"}\n')
    a, b = D.load_questions(f)
    assert (a.id, a.question, a.cards, a.topic, a.gold_answer) == ("live:a", "Can I?", ["Shock"], "t", "No.")
    assert a.source_ref == {"kind": "none", "passage": ""} and a.split == "live"
    assert b.id.startswith("q-") and b.id == D.live_item("Other?").id   # stable id from text
    f.write_text('{"id": "x", "question": "A"}\n{"id": "x", "question": "B"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        D.load_questions(f)
    with pytest.raises(ValueError):
        D.live_item("   ")


def test_batch_file_is_valid():
    qs = D.load_questions(D.Path("questions/live_v1.jsonl"))
    assert len(qs) == 20 and len({q.id for q in qs}) == 20 and all(q.gold_answer for q in qs)
