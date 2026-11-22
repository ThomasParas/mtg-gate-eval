"""Label stage: judge flow, skips, hand-check export and audit — no network, no cost."""

import csv
import json
from types import SimpleNamespace

import pytest

from mtg_gate import llm
from mtg_gate.eval import labels as L
from mtg_gate.eval.dataset import EvalItem
from mtg_gate.llm import Budget
from mtg_gate.pipeline.record import DraftAnswer, PipelineRecord


class JudgeClient:
    """Fake Anthropic client: verdict "correct" unless the draft verdict starts with 'No'."""

    def __init__(self, stop="end_turn"):
        self.calls, self.stop = 0, stop
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        user = kw["messages"][0]["content"]
        ok = "DRAFT verdict: No" not in user
        body = json.dumps({"correct": ok, "confidence": "high", "gold_issue": False,
                           "rationale": "fake"})
        return SimpleNamespace(
            model=kw["model"], _request_id=f"req_{self.calls}", stop_reason=self.stop,
            stop_details=None, usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
            content=[SimpleNamespace(type="text", text=body)])


def _item(i, gold="Yes."):
    return EvalItem(id=f"it{i}", question=f"q{i}?", cards=[], gold_answer=gold,
                    answer_type="yes_no", gold_rules=[], topic="other", difficulty=1,
                    source="cr_example", source_ref={"kind": "cr_example", "passage": f"p{i}",
                                                     "rule_id": None, "oracle_id": None},
                    split="dev", generator_meta={})


def _rec(i, verdict="Yes", draft=True):
    return PipelineRecord(
        item_id=f"it{i}", question=f"q{i}?", cards=[], rules=[],
        draft=DraftAnswer(verdict, "because", [], []) if draft else None, held_out={},
        meta={"generator": {"model": "claude-sonnet-5-5"}, **({} if draft else {"skipped": "refusal"})})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "LEDGER_PATH", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(L, "LABELS_DIR", tmp_path / "labels")
    monkeypatch.setattr(L, "load_chunks", lambda _p: {})
    monkeypatch.setenv("MTG_GATE_PROJECT_BUDGET_USD", "1000")
    client = JudgeClient()
    monkeypatch.setattr(llm, "_client", client)
    return client, tmp_path / "ledger.jsonl"


def test_judge_labels_drafts_and_marks_missing_answers(env):
    client, ledger = env
    items = {f"it{i}": _item(i) for i in range(4)}
    recs = [_rec(0), _rec(1, "No"), _rec(2, draft=False), _rec(3)]
    labels = L.judge(items, recs, "dev", Budget(max_usd=5, ledger_path=ledger))
    assert [l.status for l in labels] == ["judged", "judged", "no_answer", "judged"]
    assert [l.correct for l in labels] == [True, False, None, True]
    assert client.calls == 3                                    # no call for the missing draft
    assert all(l.judge_model == L.JUDGE_MODEL and l.rubric == L.RUBRIC_VERSION for l in labels)
    assert labels[0].generator_model == "claude-sonnet-5-5"     # model strings recorded
    L.write_labels(labels, "dev")
    assert [l.correct for l in L.load_labels("dev")] == [True, False, None, True]


def test_judge_skip_is_recorded_not_fatal(env, monkeypatch):
    client, ledger = env
    client.stop = "refusal"
    labels = L.judge({"it0": _item(0)}, [_rec(0)], "dev", Budget(max_usd=5, ledger_path=ledger))
    assert labels[0].status == "judge_skipped" and labels[0].correct is None


def test_judge_prompt_shows_ground_truth_not_retrieved_evidence():
    it, rec = _item(0, gold="No, because X."), _rec(0, "Yes")
    p = L.judge_prompt(it, rec, {})
    assert "No, because X." in p and "p0" in p and "DRAFT verdict: Yes" in p


def test_handcheck_sample_is_seeded_uniform_and_skips_unjudged():
    labs = [L.Label(f"it{i}", "dev", "judged" if i % 5 else "no_answer", True, "high", False,
                    "", L.RUBRIC_VERSION, "j", "g", {}) for i in range(60)]
    a, b = L.sample_handcheck(labs, 25), L.sample_handcheck(list(reversed(labs)), 25)
    assert [x.item_id for x in a] == [x.item_id for x in b]     # order-independent, seeded
    assert len(a) == 25 and all(x.status == "judged" for x in a)


def test_export_then_audit_computes_agreement(env):
    _, ledger = env
    items = {f"it{i}": _item(i) for i in range(30)}
    recs = [_rec(i, "No" if i < 6 else "Yes") for i in range(30)]
    labels = L.judge(items, recs, "dev", Budget(max_usd=5, ledger_path=ledger))
    p = L.export_handcheck(labels, items, {r.item_id: r for r in recs}, "dev", 26)
    rows = list(csv.DictReader(p.open()))
    assert len(rows) == 26 and "judge" not in ",".join(rows[0].keys())   # human grades blind
    with pytest.raises(FileExistsError):
        L.export_handcheck(labels, items, {r.item_id: r for r in recs}, "dev", 26)
    # Human agrees with the judge everywhere except one item, and leaves one blank.
    judge_says = {l.item_id: l.correct for l in labels}
    for k, r in enumerate(rows):
        r["human_correct"] = "" if k == 0 else ("n" if judge_says[r["item_id"]] else "y") \
            if k == 1 else ("y" if judge_says[r["item_id"]] else "n")
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=L.HANDCHECK_COLS)
        w.writeheader()
        w.writerows(rows)
    rep = L.audit(labels, "dev")
    assert rep["n_graded"] == 25 and rep["meets_minimum"]
    assert rep["agreement"] == pytest.approx(24 / 25)
    assert len(rep["disagreements"]) == 1 and len(rep["ungraded_item_ids"]) == 1
    lo, hi = rep["judge_error_rate_95ci"]
    assert 0 < lo < 0.04 < hi < 0.25


def test_wilson_interval_edges():
    assert L.wilson(0, 0) == (0.0, 1.0)
    lo, hi = L.wilson(0, 25)
    assert lo == 0.0 and 0.1 < hi < 0.15                        # 0 errors in 25 is not "0%"


def test_partial_runs_merge_instead_of_overwriting(env):
    _, ledger = env
    items = {f"it{i}": _item(i) for i in range(3)}
    L.write_labels(L.judge(items, [_rec(0), _rec(1)], "dev", Budget(max_usd=5, ledger_path=ledger)), "dev")
    merged = L.merge_labels("dev", L.judge(items, [_rec(2, "No")], "dev",
                                            Budget(max_usd=5, ledger_path=ledger)))
    assert [(l.item_id, l.correct) for l in merged] == [("it0", True), ("it1", True), ("it2", False)]
