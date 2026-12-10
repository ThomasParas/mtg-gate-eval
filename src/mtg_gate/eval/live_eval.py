"""Run the live split end to end: draft -> Jev score -> primary judge -> second judge.

Every stage resumes: items already drafted, scored or judged are kept and skipped, and
results are merged into the split's files (``data/records/live.jsonl``,
``data/gates/live/jev.post.jsonl``, ``data/labels/live[.<judge>].jsonl``), so a 5-item
pilot followed by the full run pays for each item once. One cap covers the whole run:
each stage gets a Budget for what is left of it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from mtg_gate.eval.dataset import EvalItem, load_items
from mtg_gate.gates.base import load_scores, scores_path, write_scores
from mtg_gate.llm import Budget
from mtg_gate.pipeline.record import PipelineRecord, load_records
from mtg_gate.pipeline.run import DEFAULT_PROMPT, RECORDS_DIR

SPLIT = "live"
RECORDS_PATH = RECORDS_DIR / f"{SPLIT}.jsonl"


def key(prompt: str = DEFAULT_PROMPT) -> str:
    """File key for a drafting-prompt version: v1 keeps the original ``live`` files; later
    versions write beside them (``live.v2``) so earlier results are never overwritten."""
    return SPLIT if prompt == "v1" else f"{SPLIT}.{prompt}"


def records_path(prompt: str = DEFAULT_PROMPT):
    return RECORDS_DIR / f"{key(prompt)}.jsonl"


@dataclass
class Todo:
    items: list[EvalItem]
    draft: list[str]            # item ids still to draft
    score: list[str]            # drafted ids still to score (assumes drafted ones too)
    judge: list[str]
    judge2: list[str]


def _records(prompt: str = DEFAULT_PROMPT) -> dict[str, PipelineRecord]:
    p = records_path(prompt)
    return {r.item_id: r for r in load_records(p)} if p.exists() else {}


def _labelled(model: str, prompt: str = DEFAULT_PROMPT) -> set[str]:
    from mtg_gate.eval.labels import labels_path, load_labels
    if not labels_path(key(prompt), model).exists():
        return set()
    return {l.item_id for l in load_labels(key(prompt), model) if l.status != "judge_skipped"}


def plan(limit: int = 0, prompt: str = DEFAULT_PROMPT, ids: list[str] | None = None) -> Todo:
    from mtg_gate.eval.labels import JUDGE_MODEL, SECOND_JUDGE_MODEL
    k = key(prompt)
    items = load_items(split=SPLIT)
    if ids:
        want = set(ids)
        items = [i for i in items if i.id in want]
    if limit:
        items = items[:limit]
    recs = _records(prompt)
    scored = ({r.item_id for r in load_scores(k, "jev", "post")}
              if scores_path(k, "jev", "post").exists() else set())
    ids = [i.id for i in items]
    j1, j2 = _labelled(JUDGE_MODEL, prompt), _labelled(SECOND_JUDGE_MODEL, prompt)
    no_draft = {i for i in ids if i in recs and recs[i].draft is None}
    return Todo(items, [i for i in ids if i not in recs],
                [i for i in ids if i not in scored and i not in no_draft],
                [i for i in ids if i not in j1], [i for i in ids if i not in j2])


def run(todo: Todo, cap: float, model: str, effort: str, log=print, prompt: str = DEFAULT_PROMPT) -> dict:
    from mtg_gate.eval.labels import (JUDGE_MODEL, SECOND_JUDGE_MODEL, judge, merge_labels,
                                      write_labels)
    from mtg_gate.gates.jev import JevGate
    from mtg_gate.gates.run import score_records
    from mtg_gate.pipeline.run import Pipeline

    spent = {}

    k, out = key(prompt), records_path(prompt)

    def budget(stage):
        left = cap - sum(spent.values())
        return Budget(max_usd=max(left, 0.0), stage=f"{stage}:{k}")

    by_id = {i.id: i for i in todo.items}
    recs = _records(prompt)

    # 1. drafts
    if todo.draft:
        b = budget("run-pipeline")
        pipe = Pipeline(model=model, effort=effort, prompt=prompt)
        for n, iid in enumerate(todo.draft, 1):
            rec = pipe.answer(pipe.evidence(by_id[iid]), b)
            recs[iid] = rec
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(r.to_json() + "\n" for r in recs.values()))
            b.item_done(paid=not rec.meta.get("cached"), remaining=len(todo.draft) - n)
        spent["draft"] = b.spent_usd
        log(f"  drafts: {len(todo.draft)} ({b.summary()})")
    mine = [recs[i] for i in by_id if i in recs]

    # 2. Jev (post variant: the deployed gate)
    to_score = [recs[i] for i in todo.score if i in recs and recs[i].draft is not None]
    if to_score:
        b = budget("run-gates")
        old = (load_scores(k, "jev", "post")
               if scores_path(k, "jev", "post").exists() else [])
        new = score_records(JevGate("post", b), to_score, k, "post")
        keep = {r.item_id: r for r in old}
        keep.update({r.item_id: r for r in new})
        write_scores(list(keep.values()), k, "jev", "post")
        spent["jev"] = b.spent_usd
        log(f"  jev: {len(new)} scored ({b.summary()})")

    # 3-4. judges
    for stage, mdl, ids in (("judge", JUDGE_MODEL, todo.judge),
                          ("judge2", SECOND_JUDGE_MODEL, todo.judge2)):
        rs = [recs[i] for i in ids if i in recs]
        if not rs:
            continue
        b = budget("label")
        labs = judge(by_id, rs, k, b, model=mdl, effort="medium")
        write_labels(merge_labels(k, labs, mdl), k, mdl)
        spent[stage] = b.spent_usd
        log(f"  {mdl}: {len(labs)} judged ({b.summary()})")
    return {"spent": spent, "total": sum(spent.values()), "n_items": len(mine)}


def pilot_view(ids: list[str], prompt: str = DEFAULT_PROMPT) -> list[dict]:
    """Side-by-side rows for a quick look: draft, gold, Jev score, both judges."""
    from mtg_gate.eval.labels import JUDGE_MODEL, SECOND_JUDGE_MODEL, load_labels
    k = key(prompt)
    recs = _records(prompt)
    sc = {r.item_id: r.p_correct for r in load_scores(k, "jev", "post")}
    l1 = {l.item_id: l for l in load_labels(k, JUDGE_MODEL)}
    l2 = {l.item_id: l for l in load_labels(k, SECOND_JUDGE_MODEL)}
    items = {i.id: i for i in load_items(split=SPLIT)}
    out = []
    for i in ids:
        r = recs.get(i)
        out.append({"id": i, "question": items[i].question, "gold": items[i].gold_answer,
                    "draft": f"{r.draft.verdict} — {r.draft.explanation}" if r and r.draft else None,
                    "p_jev": sc.get(i),
                    "judge": None if i not in l1 else (l1[i].correct, l1[i].gold_issue, l1[i].rationale),
                    "judge2": None if i not in l2 else (l2[i].correct, l2[i].rationale)})
    return out


def dump(rows: list[dict]) -> str:
    return json.dumps(rows, indent=1, ensure_ascii=False)
