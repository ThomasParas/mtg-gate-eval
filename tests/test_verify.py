"""Verifier gate and live-verify plumbing — offline; the LLM call is mocked."""

import json

import pytest

from mtg_gate.eval import live_eval as LE
from mtg_gate.eval import live_verify as LV
from mtg_gate.gates import base as B
from mtg_gate.gates import verify as V
from mtg_gate.gates.base import GateError
from mtg_gate.llm import Budget, Truncated
from mtg_gate.pipeline.record import DraftAnswer, PipelineRecord


def rec(i, draft=True):
    return PipelineRecord(i, f"{i}?", [], [], DraftAnswer("Yes", "because 608.2b", [], []) if draft
                          else None, {})


def fake_call(p, verdict="correct", cached=False, calls=None):
    def call(**kw):
        if calls is not None:
            calls.append(kw)
        return {"data": {"own_conclusion": "c", "rationale": "r", "draft_verdict": verdict,
                         "p_correct": p},
                "meta": {"model": kw["model"], "request_id": "r", "cost_usd": 0.02,
                         "latency_ms": 5.0, "output_tokens": 900}, "cached": cached}
    return call


def test_gate_name_per_model():
    assert V.gate_name("claude-opus-5-5") == "verify-opus-5-5"
    assert V.gate_name("deepseek-ai/DeepSeek-V4-Pro") == "verify-deepseek-v4-pro"


def test_schema_reasons_before_judging():
    props = list(V.SCHEMA["properties"])
    assert props.index("own_conclusion") < props.index("draft_verdict") < props.index("p_correct")
    # Opus refuses requests to write out its reasoning ("reasoning_extraction")
    assert "analysis" not in props and "step by step" not in V.SYSTEM.lower()


def test_prompt_never_contains_gold():
    u = V.user_prompt(rec("x"))
    assert "DRAFT ANSWER" in u and "gold" not in u.lower() and "gold" not in V.SYSTEM.lower()


def test_score_clamps_and_records(monkeypatch):
    calls = []
    monkeypatch.setattr(V.llm, "structured_call", fake_call(1.7, calls=calls))
    g = V.VerifierGate(Budget(1.0, "t"))
    r = g.score(rec("x"))
    assert r.p_correct == 1.0 and r.cost_usd == 0.02 and r.raw["draft_verdict"] == "correct"
    assert calls[0]["model"] == V.VERIFY_MODEL and calls[0]["system"] == V.SYSTEM
    monkeypatch.setattr(V.llm, "structured_call", fake_call(-0.2, "incorrect", cached=True))
    r = g.score(rec("y"))
    assert r.p_correct == 0.0 and r.cost_usd == 0.0 and r.raw["cached"]


def test_skips_become_gate_errors(monkeypatch):
    def boom(**kw):
        raise Truncated("max_tokens", {}, cached=False)
    monkeypatch.setattr(V.llm, "structured_call", boom)
    g = V.VerifierGate(Budget(1.0, "t"))
    with pytest.raises(GateError):
        g.score(rec("x"))
    with pytest.raises(GateError):
        g.score(rec("x", draft=False))


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(LE, "RECORDS_DIR", tmp_path)
    monkeypatch.setattr(B, "GATES_DIR", tmp_path / "gates")
    for mod in (LE, LV):
        monkeypatch.setattr(mod, "scores_path",
                            lambda s, g, v: tmp_path / "gates" / s / f"{g}.{v}.jsonl")
    recs = [rec("a"), rec("b"), rec("c", draft=False), rec("d")]
    (tmp_path / "live.v2.jsonl").write_text("".join(r.to_json() + "\n" for r in recs))
    return tmp_path


def test_plan_run_resume(live, monkeypatch):
    t = LV.plan("v2")
    assert [r.item_id for r in t.recs] == ["a", "b", "d"]          # undrafted c is out
    assert [r.item_id for r in LV.plan("v2", ids=["d", "a"]).recs] == ["d", "a"]
    monkeypatch.setattr(V.llm, "structured_call", fake_call(0.8))
    res = LV.run(LV.plan("v2", limit=2), 1.0, "v2", log=lambda *_: None)
    assert res["n"] == 2 and res["gate"] == "verify-opus-5-5"
    t = LV.plan("v2")
    assert [r.item_id for r in t.todo] == ["d"]                      # resumes
    LV.run(t, 1.0, "v2", log=lambda *_: None)
    rows = [json.loads(l) for l in (live / "gates" / "live.v2" / "verify-opus-5-5.post.jsonl").open()]
    assert sorted(r["item_id"] for r in rows) == ["a", "b", "d"]


def test_guard_hook_covers_live_verify():
    import importlib.util
    import pathlib
    hook = pathlib.Path.home() / ".claude" / "hooks" / "paid-run-guard.py"
    if not hook.exists():
        pytest.skip("no global paid-run guard on this machine")
    spec = importlib.util.spec_from_file_location("guard", hook)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.check("mtg-gate live-verify --limit 5")
    assert not m.check("mtg-gate live-verify --dry-run")
    assert not m.check("mtg-gate live-verify --report")
