"""Live split plumbing: items, judge prompt, resumable plan — offline, no cost."""

import json

import pytest

from mtg_gate.eval import dataset as DS
from mtg_gate.eval import labels as LB
from mtg_gate.eval import live_eval as LE
from mtg_gate.eval import live_source as LS
from mtg_gate.pipeline.record import DraftAnswer, PipelineRecord

ROWS = [{"id": f"ci:1:q{i}", "question": f"Q{i}?", "cards": ["Shock"],
         "reference": "No. See 608.2b and 702.11b; it fizzles.", "topic": "ci:1", "article": 1,
         "published": "2025-07-07", "split": "tune" if i % 2 else "holdout"} for i in range(4)]


@pytest.fixture
def live(tmp_path, monkeypatch):
    p = tmp_path / "set.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    monkeypatch.setattr(LS, "SET_PATH", p)
    return tmp_path


def test_live_items(live):
    it = DS.load_items(split="live")
    assert [i.id for i in it] == [r["id"] for r in ROWS]
    a = it[1]
    assert a.split == "live" and a.source == "live" and a.gold_answer.startswith("No.")
    assert a.source_ref == {"kind": "judge_answer", "passage": a.gold_answer}
    assert a.gold_rules == ["608.2b", "702.11b"]
    assert a.generator_meta == {"live_split": "tune", "article": 1, "published": "2025-07-07"}


def test_live_judge_prompt_has_gold_once_and_flags_drift(live):
    it = DS.load_items(split="live")[0]
    rec = PipelineRecord(it.id, it.question, [], [], DraftAnswer("Yes", "because", [], []), {})
    p = LB.judge_prompt(it, rec, {})
    assert p.count(it.gold_answer) == 1 and "certified Magic judge" in p
    assert "2025-07-07" in p and "gold_issue = true" in p and "DRAFT verdict: Yes" in p


def test_plan_resumes(live, monkeypatch):
    monkeypatch.setattr(LE, "RECORDS_DIR", live)
    from mtg_gate.gates import base as B
    monkeypatch.setattr(B, "GATES_DIR", live / "gates")
    monkeypatch.setattr(LE, "scores_path", lambda s, g, v: live / "gates" / s / f"{g}.{v}.jsonl")
    monkeypatch.setattr(LB, "LABELS_DIR", live / "labels")
    t = LE.plan(prompt="v1")
    assert len(t.draft) == len(t.score) == len(t.judge) == len(t.judge2) == 4
    assert [i.id for i in LE.plan(limit=2, prompt="v1").items] == ["ci:1:q0", "ci:1:q1"]
    recs = [PipelineRecord("ci:1:q0", "Q0?", [], [], DraftAnswer("Yes", "b", [], []), {}),
            PipelineRecord("ci:1:q1", "Q1?", [], [], None, {"skipped": "refusal"})]
    (live / "live.jsonl").write_text("".join(r.to_json() + "\n" for r in recs))
    t = LE.plan(prompt="v1")
    assert t.draft == ["ci:1:q2", "ci:1:q3"]
    assert "ci:1:q1" not in t.score and "ci:1:q0" in t.score          # no draft: nothing to score
    LB.write_labels([LB.Label("ci:1:q0", "live", "judged", True, "high", False, "ok",
                              LB.RUBRIC_VERSION, LB.JUDGE_MODEL, None, {})], "live")
    assert "ci:1:q0" not in LE.plan(prompt="v1").judge and "ci:1:q0" in LE.plan(prompt="v1").judge2


def test_prompt_versions_keep_separate_files(live, monkeypatch):
    monkeypatch.setattr(LE, "RECORDS_DIR", live)
    from mtg_gate.gates import base as B
    monkeypatch.setattr(B, "GATES_DIR", live / "gates")
    monkeypatch.setattr(LE, "scores_path", lambda s, g, v: live / "gates" / s / f"{g}.{v}.jsonl")
    monkeypatch.setattr(LB, "LABELS_DIR", live / "labels")
    assert LE.key("v1") == "live" and LE.key("v2") == "live.v2"
    assert LE.records_path("v2") == live / "live.v2.jsonl"
    rec = PipelineRecord("ci:1:q0", "Q0?", [], [], DraftAnswer("Yes", "b", [], []), {})
    (live / "live.jsonl").write_text(rec.to_json() + "\n")        # v1 drafted q0 ...
    assert "ci:1:q0" not in LE.plan(prompt="v1").draft
    assert "ci:1:q0" in LE.plan(prompt="v2").draft                 # ... v2 still has to
    assert [i.id for i in LE.plan(prompt="v2", ids=["ci:1:q3", "ci:1:q1"]).items] == ["ci:1:q1", "ci:1:q3"]


def test_v2_prompt_puts_explanation_before_verdict():
    from mtg_gate.pipeline import run as R
    system, schema = R.PROMPTS["v2"]
    assert list(schema["properties"])[:2] == ["explanation", "verdict"]
    assert system.index("explanation") < system.index("verdict")
    assert R.PROMPTS["v1"] == (R.GEN_SYSTEM, R.GEN_SCHEMA)          # v1 unchanged: caches stay valid


def test_v2_is_default_and_old_records_count_as_v1():
    from mtg_gate.pipeline import run as R
    assert R.DEFAULT_PROMPT == "v2" and LE.key() == "live.v2"
    assert R.record_prompt(PipelineRecord("x", "Q?", [], [], None, {}, meta={})) == "v1"
    assert R.record_prompt(PipelineRecord("x", "Q?", [], [], None, {}, meta={"prompt": "v2"})) == "v2"


def test_run_pipeline_refuses_to_overwrite_other_prompt(tmp_path, monkeypatch, capsys):
    from mtg_gate import cli
    from mtg_gate.pipeline import run as R
    monkeypatch.setattr(R, "RECORDS_DIR", tmp_path)
    rec = PipelineRecord("x", "Q?", [], [], DraftAnswer("Yes", "b", [], []), {})   # pre-option = v1
    (tmp_path / "dev.jsonl").write_text(rec.to_json() + "\n")
    assert cli.main(["run-pipeline", "--split", "dev", "--dry-run"]) == 2
    assert "Refusing" in capsys.readouterr().out
    assert cli.main(["run-pipeline", "--split", "dev", "--prompt", "v1", "--dry-run"]) == 0
