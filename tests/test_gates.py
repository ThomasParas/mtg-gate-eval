"""Paid gates (logprob, Jev) with fake HTTP, plus the evaluate() join — offline, no cost."""

import json
import math

import numpy as np
import pytest

from mtg_gate import llm
from mtg_gate.eval import labels as L
from mtg_gate.gates import base as B
from mtg_gate.gates import jev as J
from mtg_gate.gates import logprob as LP
from mtg_gate.gates import run as R
from mtg_gate.llm import Budget, BudgetExceeded
from mtg_gate.pipeline.record import DraftAnswer, PipelineRecord, RuleEvidence


def _rec(i, verdict="Yes"):
    return PipelineRecord(item_id=f"it{i}", question=f"Can I do thing {i}?", cards=[],
                          rules=[RuleEvidence("100.1", "Some rule text.", "hybrid", 0.03)],
                          draft=DraftAnswer(verdict, "because", ["100.1"], [True]), held_out={})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "GATE_CACHE_DIR", tmp_path / "gcache")
    monkeypatch.setattr(B, "GATES_DIR", tmp_path / "gates")
    monkeypatch.setattr(R, "GATES_DIR", tmp_path / "gates")
    monkeypatch.setattr(L, "LABELS_DIR", tmp_path / "labels")
    monkeypatch.setenv("MTG_GATE_PROJECT_BUDGET_USD", "1000")
    return tmp_path


def test_gate_context_variants_differ_only_by_draft():
    r = _rec(0)
    post, pre = B.gate_context(r, "post"), B.gate_context(r, "pre")
    assert "DRAFT ANSWER" in post and "DRAFT ANSWER" not in pre
    assert post.startswith(pre)


def test_normalize_and_answer_logprob_by_offset():
    assert LP.normalize(math.log(0.6), math.log(0.2)) == pytest.approx(0.75)
    assert LP.normalize(-1000.0, -1001.0) == pytest.approx(1 / (1 + math.exp(-1)))  # stable
    lp = {"text_offset": [0, 5, 10, 12, 14], "token_logprobs": [None, -1.0, -0.5, -0.25, -9.0]}
    assert LP.answer_logprob(lp, 10, 14) == pytest.approx(-0.75)    # multi-token answer
    with pytest.raises(ValueError):
        LP.answer_logprob(lp, 0, 4)                                  # None logprob


class FakeEcho:
    """Completions endpoint with echo: the answer token sits after the prompt prefix."""

    def __init__(self, lp_yes=math.log(0.8), lp_no=math.log(0.2)):
        self.calls, self.urls, self.bodies = 0, [], []
        self.lp = {"Yes": lp_yes, "No": lp_no}

    def __call__(self, body, url=None):
        self.calls += 1
        self.urls.append(url)
        self.bodies.append(body)
        text = body["prompt"]
        ans = "Yes" if text.endswith("Yes") else "No"
        start = len(text) - len(ans)
        return {"id": f"e{self.calls}", "model": body["model"],
                "choices": [{"text": text + "<|im_end|>", "logprobs": {
                    "tokens": ["<|im_start|>", "x", ans, "<|im_end|>"],
                    "text_offset": [0, 5, start, len(text)],
                    "token_logprobs": [None, -0.3, self.lp[ans], -0.01]}}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 1}}


def test_logprob_gate_scores_yes_and_no_and_caches(env, monkeypatch):
    fake = FakeEcho()
    monkeypatch.setattr(llm, "_deepinfra_post", fake)
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl", stage="run-gates:logprob:dev")
    g = LP.LogprobGate("post", b, model="Qwen/Qwen3.5-9B")
    r = g.score(_rec(0))
    assert fake.calls == 2 and set(fake.urls) == {LP.COMPLETIONS_URL}
    body = fake.bodies[0]
    assert body["echo"] and body["prompt"].endswith("</think>\n\nYes")
    assert B.GATE_QUESTION["post"] in body["prompt"] and "<|im_start|>system" in body["prompt"]
    assert r.p_correct == pytest.approx(0.8)
    assert r.cost_usd == pytest.approx(2 * (2000 * 0.10e-6 + 0.15e-6))
    assert g.is_cached(_rec(0)) and g.score(_rec(0)).raw["cached"] and fake.calls == 2
    rows = (env / "ledger.jsonl").read_text().splitlines()
    assert len(rows) == 2 and json.loads(rows[0])["model"] == "Qwen/Qwen3.5-9B"


def test_logprob_gate_respects_budget(env, monkeypatch):
    monkeypatch.setattr(llm, "_deepinfra_post", FakeEcho())
    b = Budget(max_usd=0.0, ledger_path=env / "ledger.jsonl")
    with pytest.raises(BudgetExceeded):
        LP.LogprobGate("pre", b).score(_rec(1))


def test_default_model_is_llama_with_template():
    assert LP.LOGPROB_MODEL in LP.TEMPLATES and LP.LOGPROB_MODEL in llm.PRICES
    p = LP.LogprobGate("post", None).prefix(_rec(0))
    assert p.startswith("<|begin_of_text|>") and p.endswith("assistant<|end_header_id|>\n\n")


def test_logprob_gate_needs_a_template():
    with pytest.raises(ValueError, match="template"):
        LP.LogprobGate("post", None, model="some/other-model")


def test_jev_gate_sends_noul_question_and_records_returned_model(env, monkeypatch):
    sent = []

    def fake(body):
        sent.append(body)
        return {"model": "jev-1.14.0", "answers": {"gate": {"type": "noul", "noul": 0.73}},
                "usage": {"input_tokens": 3000, "output_tokens": 4}}
    monkeypatch.setattr(J, "_post", fake)
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    g = J.JevGate("pre", b)
    r = g.score(_rec(2))
    q = sent[0]["questions"]["gate"]
    assert sent[0]["model"] == J.JEV_MODEL and q["type"] == "noul"
    assert q["instructions"] == B.GATE_QUESTION["pre"] and "DRAFT" not in sent[0]["state"]
    assert r.p_correct == 0.73 and r.cost_usd == pytest.approx(3000 * 0.042e-6)
    assert g.model_version == "jev-1.14.0" and r.raw["model"] == "jev-1.14.0"
    g.score(_rec(2))
    assert len(sent) == 1                                          # cached


def test_jev_missing_key_fails_cleanly(env, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        J._post({})


def test_evaluate_joins_labels_and_reports_cis(env):
    rng = np.random.default_rng(0)
    n = 60
    correct = rng.random(n) < 0.8
    labs = [L.Label(f"it{i}", "dev", "judged", bool(c), "high", False, "", L.RUBRIC_VERSION,
                    L.JUDGE_MODEL, "g", {}) for i, c in enumerate(correct)]
    labs.append(L.Label("itX", "dev", "no_answer", None, None, None, "", L.RUBRIC_VERSION,
                        L.JUDGE_MODEL, "g", {}))
    L.write_labels(labs, "dev")
    good = [B.ScoreRow(f"it{i}", "good", "post", float(0.6 * c + 0.4 * rng.random()), 5.0, 0.001, "m")
            for i, c in enumerate(correct)]
    B.write_scores(good, "dev", "good", "post")
    B.write_scores([B.ScoreRow(f"it{i}", "random", "post", float(rng.random()), 0, 0, None)
                    for i in range(n)], "dev", "random", "post")
    res = R.evaluate("dev", ["good", "random"], ["post"])
    e = res["gates"]["good.post"]
    assert e["n"] == n and res["labels"]["excluded"] == {"itX": "no_answer"}
    assert e["raw"]["auroc"] > 0.9 and e["raw"]["ci"]["auroc"][0] > 0.7
    assert "platt" in e and "isotonic" in e and "platt" not in res["gates"]["random.post"]
    assert e["cost_per_1k_usd"] == pytest.approx(1.0)
    pair = res["paired"]["good - random (post)"]
    assert pair["diff"] > 0.3 and pair["excludes_zero"]
    assert "| good | post | 60 |" in R.results_table(res)


def test_provider_errors_skip_item_then_circuit_break(env, monkeypatch):
    class Flaky:
        name, model = "flaky", "m"

        def __init__(self, bad):
            self.bad = bad

        def score(self, rec):
            if rec.item_id in self.bad:
                raise B.GateError(f"{rec.item_id}: HTTP 500")
            from mtg_gate.gates.base import GateResult
            return GateResult(0.7, 1.0, 0.0, {"cached": True})
    recs = [_rec(i) for i in range(10)]
    rows = R.score_records(Flaky({"it3"}), recs, "dev", "post")
    assert [r.item_id for r in rows] == [f"it{i}" for i in range(10) if i != 3]
    with pytest.raises(B.GateError, match="consecutive"):
        R.score_records(Flaky({f"it{i}" for i in range(2, 9)}), recs, "dev", "post")
    assert len(B.load_scores("dev", "flaky", "post")) == 2       # progress saved


def test_model_without_echo_logprobs_fails_clearly(env, monkeypatch):
    monkeypatch.setattr(llm, "_deepinfra_post", lambda body, url=None: {
        "id": "z", "model": body["model"], "choices": [{"text": "", "logprobs": None}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 1}})
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    with pytest.raises(LP.NoEchoLogprobs):
        LP.LogprobGate("post", b, model="Qwen/Qwen3-14B").score(_rec(0))
    assert b.calls == 1                                          # stops after one call


def test_network_errors_retry_then_become_gate_errors(env, monkeypatch):
    import httpx
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-not-a-key")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = {"n": 0}

    class Flaky:
        def post(self, *a, **k):
            calls["n"] += 1
            if calls["n"] < 3:
                raise httpx.ReadError("Connection reset by peer")
            return httpx.Response(200, json={"ok": True})
    monkeypatch.setattr(llm, "_http", Flaky())
    assert llm._deepinfra_post({}) == {"ok": True} and calls["n"] == 3   # recovered

    class Dead:
        def post(self, *a, **k):
            raise httpx.ConnectError("down")
    monkeypatch.setattr(llm, "_http", Dead())
    with pytest.raises(RuntimeError, match="network error"):
        llm._deepinfra_post({})
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    with pytest.raises(B.GateError, match="network error"):              # skip, not crash
        LP.LogprobGate("post", b).score(_rec(5))


def test_jev_network_error_becomes_gate_error(env, monkeypatch):
    import httpx
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-not-a-key")
    monkeypatch.setattr(J.time, "sleep", lambda s: None)

    class Dead:
        def post(self, *a, **k):
            raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(J, "_http", Dead())
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    with pytest.raises(B.GateError, match="network error"):
        J.JevGate("post", b).score(_rec(6))
