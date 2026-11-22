"""Second judge (DeepInfra), cross-judge comparison and the review packet — offline."""

import csv
import json
from types import SimpleNamespace

import pytest

from mtg_gate import llm
from mtg_gate.eval import labels as L
from mtg_gate.llm import Budget, Malformed, Truncated
from test_labels import _item, _rec

DS = "deepseek-ai/DeepSeek-V4-Pro"
GOOD = {"correct": True, "confidence": "high", "gold_issue": False, "rationale": "ok"}


class FakeDI:
    def __init__(self, content, finish="stop"):
        self.content, self.finish, self.calls, self.bodies = content, finish, 0, []

    def __call__(self, body):
        self.calls += 1
        self.bodies.append(body)
        return {"id": f"di_{self.calls}", "model": body["model"],
                "choices": [{"finish_reason": self.finish,
                             "message": {"content": self.content}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache" / "anthropic")
    monkeypatch.setattr(L, "LABELS_DIR", tmp_path / "labels")
    monkeypatch.setattr(L, "load_chunks", lambda _p: {})
    monkeypatch.setenv("MTG_GATE_PROJECT_BUDGET_USD", "1000")
    return tmp_path


def _call(budget):
    return llm.structured_call(system="s", user="u", schema=L.JUDGE_SCHEMA, budget=budget,
                               model=DS, max_tokens=4000)


def test_deepinfra_call_is_priced_ledgered_and_cached(env, monkeypatch):
    fake = FakeDI("```json\n" + json.dumps(GOOD) + "\n```")
    monkeypatch.setattr(llm, "_deepinfra_post", fake)
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    r = _call(b)
    assert r["data"] == GOOD and not r["cached"]
    assert r["meta"]["cost_usd"] == pytest.approx(1000 * 1.30e-6 + 200 * 2.60e-6)
    rf = fake.bodies[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] == L.JUDGE_SCHEMA
    assert "JSON schema" in fake.bodies[0]["messages"][0]["content"]
    assert _call(b)["cached"] and fake.calls == 1                 # second call is free
    assert (env / "cache" / "deepinfra").is_dir()                 # separate cache dir
    row = json.loads((env / "ledger.jsonl").read_text())
    assert row["model"] == DS and "key" not in json.dumps(row).lower()


@pytest.mark.parametrize("content,finish,exc", [
    ('{"correct": "yes"}', "stop", Malformed),                   # wrong type / missing keys
    ("not json at all", "stop", Malformed),
    (json.dumps(GOOD), "length", Truncated),
])
def test_deepinfra_bad_replies_are_billed_cached_and_skipped(env, monkeypatch, content, finish, exc):
    fake = FakeDI(content, finish)
    monkeypatch.setattr(llm, "_deepinfra_post", fake)
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    with pytest.raises(exc) as e:
        _call(b)
    assert not e.value.cached and b.spent_usd > 0
    if exc is Malformed:
        assert e.value.meta["raw_text"] == content
    with pytest.raises(exc) as e:
        _call(b)
    assert e.value.cached and fake.calls == 1


def test_missing_key_fails_before_any_spend(env, monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    b = Budget(max_usd=1, ledger_path=env / "ledger.jsonl")
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        _call(b)
    assert b.spent_usd == 0 and not (env / "ledger.jsonl").exists()


def _lab(i, ok, model=L.JUDGE_MODEL, status="judged"):
    return L.Label(f"it{i}", "dev", status, ok, "high", False, f"r{i}", L.RUBRIC_VERSION,
                   model, "g", {})


def test_second_judge_labels_go_to_their_own_file(env):
    L.write_labels([_lab(0, True)], "dev")
    L.write_labels([_lab(0, False, DS)], "dev", DS)
    assert L.labels_path("dev", DS).name == "dev.deepseek-v4-pro.jsonl"
    assert L.load_labels("dev")[0].correct is True
    assert L.load_labels("dev", DS)[0].correct is False


def test_compare_judges_agreement_kappa_and_disagreements(env):
    a = [_lab(i, i >= 2) for i in range(10)] + [_lab(10, None, status="no_answer")]
    b = [_lab(i, i >= 3, DS) for i in range(10)]
    rep = L.compare_judges(a, b, "dev")
    assert rep["n_both_judged"] == 10 and rep["agreement"] == pytest.approx(0.9)
    assert [d["item_id"] for d in rep["disagreements"]] == ["it2"]
    assert 0.6 < rep["cohens_kappa"] < 0.9
    assert "not ground truth" in rep["caveat"]


def test_review_packet_is_self_contained_blind_and_keeps_answers(env):
    items = {f"it{i}": _item(i) for i in range(40)}
    items["it3"].cards = ["Grizzly Bears"]
    recs = {f"it{i}": _rec(i) for i in range(40)}
    labels = [_lab(i, True) for i in range(40)]
    cards = {"Grizzly Bears": SimpleNamespace(name="Grizzly Bears", mana_cost="{1}{G}",
                                              type_line="Creature — Bear", oracle_text="")}
    h, c, kept = L.build_review_packet(labels, items, recs, "dev", n_random=25,
                                       disagree_ids=["it3"], cards=cards)
    page = h.read_text()
    assert "Grizzly Bears" in page and "Creature — Bear" in page and "p3" in page
    assert "r3" not in page and "judge" not in page.lower().replace("judge the", "")
    rows = list(csv.DictReader(c.open()))
    assert "it3" in {r["item_id"] for r in rows} and kept == 0
    assert {r["part"] for r in rows} <= {"random", "disagree", "random+disagree"}
    # Fill one answer, rebuild with another disagreement: the answer and numbering survive.
    rows[0]["human_correct"] = "y"
    with c.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=L.REVIEW_COLS)
        w.writeheader()
        w.writerows(rows)
    _, _, kept = L.build_review_packet(labels, items, recs, "dev", n_random=25,
                                       disagree_ids=["it3", "it39"], cards=cards)
    new = list(csv.DictReader(c.open()))
    assert kept == 1 and new[0]["item_id"] == rows[0]["item_id"] and new[0]["human_correct"] == "y"


def test_audit_uses_random_rows_only_and_counts_cant_tell(env):
    items = {f"it{i}": _item(i) for i in range(40)}
    recs = {f"it{i}": _rec(i) for i in range(40)}
    labels = [_lab(i, i % 7 != 0) for i in range(40)]
    _, c, _ = L.build_review_packet(labels, items, recs, "dev", n_random=26,
                                    disagree_ids=["it0", "it7", "it14"], cards={})
    rows = list(csv.DictReader(c.open()))
    by = {l.item_id: l.correct for l in labels}
    for k, r in enumerate(rows):
        r["human_correct"] = "?" if k == 0 else ("y" if by[r["item_id"]] else "n")
    with c.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=L.REVIEW_COLS)
        w.writeheader()
        w.writerows(rows)
    rep = L.audit(labels, "dev")
    n_rand = sum("random" in r["part"] for r in rows)
    assert rep["n_sampled"] == n_rand and len(rep["cant_tell_item_ids"]) == 1
    assert rep["n_graded"] == n_rand - ("random" in rows[0]["part"])
    assert rep["agreement"] == 1.0
    assert rep["cross_judge_review"]["n_graded"] >= 2
