"""Correctness labels (spec §6, milestone 3).

1. An LLM judge grades each pipeline draft against the item's gold answer with a fixed,
   versioned rubric -> ``data/labels/<split>.jsonl``.
2. A seeded random sample (>= 25 items) is exported for a *human* to grade without
   seeing the judge's label -> ``data/labels/handcheck_<split>.csv``.
3. The filled hand-check is compared to the judge -> ``data/labels/judge_audit_<split>.json``
   (agreement, judge error rate with a 95% Wilson interval, every disagreement listed).
4. An independent second judge from another model family (DeepSeek via DeepInfra) grades the
   same drafts with the same rubric -> ``data/labels/<split>.<judge-tag>.jsonl``; the two are
   compared in ``cross_judge_<split>.json``. Agreement between two LLMs is *not* ground truth.
5. The self-contained review packet (``review_<split>.html`` + ``review_<split>.csv``) shows a
   human everything needed to grade without knowing the cards: Oracle text, the official
   source passage, the cited rules' text. It holds the seeded random sample (unbiased
   estimate of judge accuracy) plus every cross-judge disagreement (targeted review).

The judge is deliberately a different model from the generator (default Opus 5.5 judging
Sonnet 5.5) to avoid self-preference bias. It sees ground truth (gold answer, the held-out
source passage, the gold rules' text), so it compares rather than re-solves.
"""

from __future__ import annotations

import csv
import html
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from mtg_gate.data import CARDS_PATH, DATA_DIR, RULES_PATH, load_chunks
from mtg_gate.eval.dataset import EvalItem
from mtg_gate.llm import Budget, Skipped, structured_call
from mtg_gate.pipeline.record import PipelineRecord

LABELS_DIR = DATA_DIR / "labels"
JUDGE_MODEL = "claude-opus-5-5"
SECOND_JUDGE_MODEL = "deepseek-ai/DeepSeek-V4-Pro"
JUDGE_MAX_TOKENS = 4000
RUBRIC_VERSION = "rubric-v1"
HANDCHECK_SEED = 20261120
HANDCHECK_MIN = 25

JUDGE_SYSTEM = """You grade answers to Magic: The Gathering rules questions against an answer key.

You are given the question, the gold answer, the authoritative source it was derived from
(an official Wizards ruling or a Comprehensive Rules example, plus the cited rules' text),
and a DRAFT answer (a short verdict plus an explanation).

Rubric (rubric-v1):
- correct = true when the draft's bottom-line answer agrees with the gold answer AND its
  explanation does not rest on a false rules claim that is central to that conclusion.
- Ignore style, length, extra correct detail, and whether rule numbers are cited exactly.
- A right verdict reached by a clearly wrong central argument is incorrect.
- If the draft hedges without committing, answers a different question, or contradicts
  itself (e.g. verdict says "Yes" but the explanation concludes "No"), it is incorrect —
  unless the explanation's committed conclusion clearly matches gold and the verdict word
  is just phrased against an awkward question; say so in the rationale.
- Judge against the authoritative source. If the gold answer itself looks wrong or the
  question's premise is impossible, set gold_issue = true and grade against the source.
- confidence: how sure you are of the label (high / medium / low).
Be strict and literal; the rationale is one or two sentences."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "correct": {"type": "boolean"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "gold_issue": {"type": "boolean"},
        "rationale": {"type": "string"},
    },
    "required": ["correct", "confidence", "gold_issue", "rationale"],
    "additionalProperties": False,
}


@dataclass
class Label:
    item_id: str
    split: str
    status: str                 # "judged" | "no_answer" | "judge_skipped"
    correct: bool | None
    confidence: str | None
    gold_issue: bool | None
    rationale: str
    rubric: str
    judge_model: str
    generator_model: str | None
    judge_meta: dict


def judge_prompt(item: EvalItem, rec: PipelineRecord, rules: dict) -> str:
    src = item.source_ref
    kind = "Official ruling" if src["kind"] == "ruling" else "Comprehensive Rules example"
    rule_txt = "\n".join(f"[CR {r}] {rules[r].text}" for r in item.gold_rules if r in rules)
    d = rec.draft
    if src["kind"] == "judge_answer":
        # Live questions: the gold answer IS the source (a certified judge's written answer,
        # mid-2025). Rules can change, so the rubric's gold_issue check matters here.
        return (f"Question:\n{item.question}\n\n"
                f"Gold answer (a certified Magic judge's written answer, published "
                f"{item.generator_meta.get('published', 'in 2025')}; it is the authoritative "
                f"source for this item, but set gold_issue = true if it conflicts with the "
                f"current Comprehensive Rules):\n{item.gold_answer}\n\n"
                f"Cited rules:\n{rule_txt or '(none)'}\n\n"
                f"DRAFT verdict: {d.verdict}\nDRAFT explanation: {d.explanation}")
    return (f"Question:\n{item.question}\n\n"
            f"Gold answer:\n{item.gold_answer}\n\n"
            f"Authoritative source ({kind}):\n{src['passage']}\n\n"
            f"Cited rules:\n{rule_txt or '(none)'}\n\n"
            f"DRAFT verdict: {d.verdict}\nDRAFT explanation: {d.explanation}")


def judge(items: dict[str, EvalItem], recs: list[PipelineRecord], split: str, budget: Budget,
          model: str = JUDGE_MODEL, effort: str = "medium") -> list[Label]:
    rules = load_chunks(RULES_PATH)
    out: list[Label] = []
    for n, rec in enumerate(recs, 1):
        item = items[rec.item_id]
        gen = (rec.meta.get("generator") or {}).get("model")
        base = dict(item_id=rec.item_id, split=split, rubric=RUBRIC_VERSION, judge_model=model,
                    generator_model=gen)
        if rec.draft is None:  # generator refused / truncated: nothing to grade
            out.append(Label(**base, status="no_answer", correct=None, confidence=None,
                             gold_issue=None, rationale=rec.meta.get("skipped", "no draft"),
                             judge_meta={}))
            continue
        try:
            r = structured_call(system=JUDGE_SYSTEM, user=judge_prompt(item, rec, rules),
                                schema=JUDGE_SCHEMA, budget=budget, model=model, effort=effort,
                                max_tokens=JUDGE_MAX_TOKENS, est_output_tokens=300)
        except Skipped as e:
            budget.item_done(paid=not e.cached, remaining=len(recs) - n)
            out.append(Label(**base, status="judge_skipped", correct=None, confidence=None,
                             gold_issue=None, rationale=f"{e.meta['reason']}: {e.meta['detail']}",
                             judge_meta=e.meta))
            print(f"  [skipped] {rec.item_id}: {e.meta['reason']}")
            continue
        budget.item_done(paid=not r["cached"], remaining=len(recs) - n)
        d = r["data"]
        out.append(Label(**base, status="judged", correct=d["correct"],
                         confidence=d["confidence"], gold_issue=d["gold_issue"],
                         rationale=d["rationale"], judge_meta=r["meta"]))
    return out


def judge_tag(model: str) -> str:
    """'' for the primary judge (labels the gates are scored on), else a short file tag."""
    return "" if model == JUDGE_MODEL else model.split("/")[-1].lower()


def labels_path(split: str, model: str = JUDGE_MODEL) -> Path:
    tag = judge_tag(model)
    return LABELS_DIR / f"{split}{'.' + tag if tag else ''}.jsonl"


def write_labels(labels: list[Label], split: str, model: str = JUDGE_MODEL) -> Path:
    p = labels_path(split, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(asdict(l), ensure_ascii=False) + "\n" for l in labels))
    return p


def merge_labels(split: str, new: list[Label], model: str = JUDGE_MODEL) -> list[Label]:
    """Existing labels for the split, updated by item_id with `new` (partial runs such as
    pilots or --ids checks add to the file instead of replacing it)."""
    old = load_labels(split, model) if labels_path(split, model).exists() else []
    by = {l.item_id: l for l in old}
    by.update({l.item_id: l for l in new})
    return sorted(by.values(), key=lambda l: l.item_id)


def load_labels(split: str, model: str = JUDGE_MODEL) -> list[Label]:
    return [Label(**json.loads(l)) for l in labels_path(split, model).open()]


# ---------------------------------------------------------------- cross-judge agreement

def compare_judges(a: list[Label], b: list[Label], split: str) -> dict:
    """Agreement and Cohen's kappa between two judges on items both actually judged."""
    bb = {l.item_id: l for l in b if l.status == "judged"}
    pairs = [(x, bb[x.item_id]) for x in a if x.status == "judged" and x.item_id in bb]
    n = len(pairs)
    agree = sum(x.correct == y.correct for x, y in pairs)
    pa = sum(x.correct for x, _ in pairs) / n if n else 0
    pb = sum(y.correct for _, y in pairs) / n if n else 0
    pe = pa * pb + (1 - pa) * (1 - pb)
    po = agree / n if n else 0
    rep = {
        "split": split, "rubric": RUBRIC_VERSION,
        "judge_a": a[0].judge_model if a else None, "judge_b": b[0].judge_model if b else None,
        "n_both_judged": n, "agreement": po if n else None,
        "cohens_kappa": (po - pe) / (1 - pe) if n and pe < 1 else None,
        "a_incorrect": sum(not x.correct for x, _ in pairs),
        "b_incorrect": sum(not y.correct for _, y in pairs),
        "caveat": "Agreement between two LLM judges is not ground truth; they can share "
                  "blind spots. Human review of disagreements + a random sample is reported "
                  "separately.",
        "disagreements": [{"item_id": x.item_id, "a_correct": x.correct, "b_correct": y.correct,
                           "a_rationale": x.rationale, "b_rationale": y.rationale}
                          for x, y in pairs if x.correct != y.correct],
    }
    p = LABELS_DIR / f"cross_judge_{split}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, indent=2))
    rep["path"] = str(p)
    return rep


# ---------------------------------------------------------------- hand-check (human audit)

HANDCHECK_COLS = ["item_id", "question", "gold_answer", "source_passage", "draft_verdict",
                  "draft_explanation", "human_correct", "human_notes"]


def handcheck_path(split: str) -> Path:
    return LABELS_DIR / f"handcheck_{split}.csv"


def sample_handcheck(labels: list[Label], n: int, seed: int = HANDCHECK_SEED) -> list[Label]:
    """Seeded uniform random sample of judged items (spec: random, >= 25). Uniform, not
    stratified, so the agreement rate is an unbiased estimate of judge accuracy."""
    pool = sorted((l for l in labels if l.status == "judged"), key=lambda l: l.item_id)
    return random.Random(seed).sample(pool, min(n, len(pool)))


def export_handcheck(labels: list[Label], items: dict[str, EvalItem],
                     recs: dict[str, PipelineRecord], split: str, n: int) -> Path:
    """Write the CSV a human fills in. The judge's label is NOT included, so the human
    grades independently; the audit joins the two afterwards."""
    p = handcheck_path(split)
    if p.exists():
        raise FileExistsError(f"{p} exists; refusing to overwrite a hand-check in progress.")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HANDCHECK_COLS)
        w.writeheader()
        for l in sample_handcheck(labels, n):
            it, rec = items[l.item_id], recs[l.item_id]
            w.writerow({"item_id": l.item_id, "question": it.question,
                        "gold_answer": it.gold_answer, "source_passage": it.source_ref["passage"],
                        "draft_verdict": rec.draft.verdict,
                        "draft_explanation": rec.draft.explanation,
                        "human_correct": "", "human_notes": ""})
    return p


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return (max(0.0, m - c), min(1.0, m + c))


CANT_TELL = "cant_tell"


def _parse_human(v: str):
    """True / False / CANT_TELL / None (blank)."""
    v = (v or "").strip().lower().replace("’", "'")
    if v in ("1", "y", "yes", "true", "t", "correct", "c"):
        return True
    if v in ("0", "n", "no", "false", "f", "incorrect", "i", "wrong"):
        return False
    if v in ("?", "x", "cant tell", "can't tell", "cant_tell", "unsure", "unknown", "skip"):
        return CANT_TELL
    return None


def audit(labels: list[Label], split: str) -> dict:
    """Compare the human grades with the judge and write judge_audit_<split>.json.

    Reads the review packet's CSV when it exists (else the older hand-check CSV). Only the
    seeded *random* rows estimate the judge's error rate; disagreement rows are reported
    separately (which judge the human sided with), since they are a biased, targeted sample.
    "Can't tell" answers are counted, never guessed into either side."""
    by_id = {l.item_id: l for l in labels}
    src = review_csv_path(split) if review_csv_path(split).exists() else handcheck_path(split)
    rows = list(csv.DictReader(src.open()))
    for r in rows:
        r.setdefault("part", "random")
    graded = [(r, _parse_human(r["human_correct"])) for r in rows]
    blank = [r["item_id"] for r, h in graded if h is None]
    cant = [r["item_id"] for r, h in graded if h == CANT_TELL]
    pairs = [(r, h, by_id[r["item_id"]]) for r, h in graded
             if isinstance(h, bool) and r["item_id"] in by_id and "random" in r["part"]]
    agree = sum(h == l.correct for _, h, l in pairs)
    n = len(pairs)
    lo, hi = wilson(n - agree, n)
    tp = sum(h is False and l.correct is False for _, h, l in pairs)   # both say wrong
    human_wrong = sum(h is False for _, h, _ in pairs)
    targeted = [(r, h, by_id[r["item_id"]]) for r, h in graded
                if isinstance(h, bool) and r["item_id"] in by_id and "disagree" in r["part"]]
    report = {
        "split": split, "rubric": RUBRIC_VERSION, "source_csv": src.name,
        "judge_model": labels[0].judge_model if labels else None,
        "n_sampled": sum("random" in r["part"] for r in rows), "n_graded": n,
        "ungraded_item_ids": blank, "cant_tell_item_ids": cant,
        "agreement": agree / n if n else None,
        "judge_error_rate": (n - agree) / n if n else None,
        "judge_error_rate_95ci": [lo, hi],
        "human_incorrect": human_wrong,
        "judge_recall_of_human_incorrect": tp / human_wrong if human_wrong else None,
        "meets_minimum": n >= HANDCHECK_MIN,
        "disagreements": [{"item_id": r["item_id"], "human_correct": h,
                           "judge_correct": l.correct, "judge_rationale": l.rationale,
                           "human_notes": r.get("human_notes", "")}
                          for r, h, l in pairs if h != l.correct],
        "cross_judge_review": {
            "n_graded": len(targeted),
            "human_sided_with_primary": sum(h == l.correct for _, h, l in targeted),
            "items": [{"item_id": r["item_id"], "human_correct": h, "primary_correct": l.correct}
                      for r, h, l in targeted],
        },
    }
    p = LABELS_DIR / f"judge_audit_{split}.json"
    p.write_text(json.dumps(report, indent=2))
    report["path"] = str(p)
    return report


# ---------------------------------------------------------------- review packet

REVIEW_COLS = ["n", "item_id", "part", "human_correct", "human_notes"]


def review_csv_path(split: str) -> Path:
    return LABELS_DIR / f"review_{split}.csv"


def review_html_path(split: str) -> Path:
    return LABELS_DIR / f"review_{split}.html"


def _card_block(names: list[str], cards) -> list[dict]:
    out = []
    for nm in names:
        c = cards.get(nm) if cards else None
        out.append({"name": c.name if c else nm,
                    "line": " ".join(x for x in (c.mana_cost, "—", c.type_line) if x) if c else "",
                    "text": c.oracle_text if c else "(card not found in Oracle data)"})
    return out


def review_entries(items: dict[str, EvalItem], recs: dict[str, PipelineRecord],
                   parts: dict[str, str], rules: dict, cards) -> list[dict]:
    """Everything a non-expert needs per item. No judge output is included (blind)."""
    out = []
    for iid, part in parts.items():
        it, rec = items[iid], recs[iid]
        src = it.source_ref
        cited = list(dict.fromkeys(it.gold_rules + list(rec.draft.cited_rules or [])))
        out.append({
            "item_id": iid, "part": part, "question": it.question,
            "cards": _card_block(it.cards, cards),
            "source_kind": {"ruling": "Official Wizards ruling",
                            "judge_answer": "A judge's written answer (Cranial Insertion, "
                                            f"{it.generator_meta.get('published', '2025')})"
                            }.get(src["kind"], "Comprehensive Rules example"),
            # live items: the official answer IS the source, so don't show it twice
            "source": "" if src["passage"] == it.gold_answer else src["passage"],
            "gold": it.gold_answer,
            "rules": [{"id": r, "text": rules[r].text} for r in cited if r in rules],
            "verdict": rec.draft.verdict, "explanation": rec.draft.explanation,
        })
    return out


_CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--card:#fff;--line:#e4e1da;--acc:#2f5d8a;--src:#eef4ec}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--mut:#a3a19b;--card:#202020;--line:#353431;--acc:#8db6de;--src:#1f2a1f}}
body{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,system-ui,sans-serif;max-width:860px;margin:0 auto;padding:24px 16px}
h1{font-size:22px;margin:0 0 6px} h2{font-size:17px;margin:32px 0 8px}
.how{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px}
.item{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:18px 0}
.hd{display:flex;justify-content:space-between;color:var(--mut);font-size:13px}
.n{font-weight:700;color:var(--acc);font-size:15px}
.lbl{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:12px 0 2px}
.q{font-weight:600} .src{background:var(--src);border-radius:8px;padding:8px 12px}
.card{border-left:3px solid var(--line);padding:2px 10px;margin:6px 0} .card b{display:block}
.card i{color:var(--mut);font-style:normal;font-size:13px}
.rule{font-size:13.5px;color:var(--mut);margin:4px 0} .draft{border-left:3px solid var(--acc);padding:2px 10px}
pre{white-space:pre-wrap;font:inherit;margin:0}
"""


def _e(x: str) -> str:
    return html.escape(x or "")


def render_review_html(entries: list[dict], split: str) -> str:
    parts = []
    for k, e in enumerate(entries, 1):
        cards = "".join(f'<div class="card"><b>{_e(c["name"])}</b><i>{_e(c["line"])}</i>'
                        f'<pre>{_e(c["text"])}</pre></div>' for c in e["cards"]) or "<i>(none)</i>"
        rules = "".join(f'<div class="rule"><b>CR {_e(r["id"])}</b> {_e(r["text"])}</div>'
                        for r in e["rules"]) or '<div class="rule">(none)</div>'
        parts.append(f"""<div class="item" id="n{k}"><div class="hd"><span class="n">#{k}</span>
<span>{_e(e['item_id'])}</span></div>
<div class="lbl">Question</div><div class="q">{_e(e['question'])}</div>
<div class="lbl">Cards involved (official Oracle text)</div>{cards}
<div class="lbl">{_e(e['source_kind'])} — the authoritative answer</div>
<div class="src">{_e(e['source'])}</div>
<div class="lbl">Answer key (written from that source)</div><div>{_e(e['gold'])}</div>
<div class="lbl">Rules referenced</div>{rules}
<div class="lbl">Draft answer to grade</div>
<div class="draft"><b>{_e(e['verdict'])}</b><pre>{_e(e['explanation'])}</pre></div></div>""")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Draft Review Packet</title><style>{_CSS}</style></head><body>
<h1>Draft review packet — {split}</h1>
<div class="how"><b>Your one question per item:</b> does the <i>draft answer</i> reach the same
conclusion as the <i>official source</i> (green box)? You don't need to know the cards — the
source states the answer; the card text and rules are there if you want them.<br><br>
Fill the <code>human_correct</code> column of <code>review_{split}.csv</code> by item number:
<b>y</b> = same conclusion and no obviously wrong reasoning · <b>n</b> = different conclusion,
contradicts itself, or dodges · <b>?</b> = can't tell (fine to use; it's counted, not guessed).
Optional note in <code>human_notes</code>.</div>
{''.join(parts)}</body></html>"""


def build_review_packet(labels: list[Label], items: dict[str, EvalItem],
                        recs: dict[str, PipelineRecord], split: str,
                        n_random: int = 30, disagree_ids: list[str] | None = None,
                        cards=None) -> tuple[Path, Path, int]:
    """Write review_<split>.html and review_<split>.csv. Rebuilding keeps any answers
    already typed into the CSV (so new disagreement items can be added later)."""
    parts: dict[str, str] = {l.item_id: "random" for l in sample_handcheck(labels, n_random)}
    for iid in disagree_ids or []:
        parts[iid] = "random+disagree" if iid in parts else "disagree"
    old = {}
    if review_csv_path(split).exists():
        old = {r["item_id"]: r for r in csv.DictReader(review_csv_path(split).open())}
    # Keep earlier item numbering stable; append new items after.
    order = [i for i in old if i in parts] + sorted(i for i in parts if i not in old)
    parts = {i: parts[i] for i in order}
    rules = load_chunks(RULES_PATH)
    if cards is None and CARDS_PATH.exists():
        from mtg_gate.data.cards import CardIndex
        cards = CardIndex.load(CARDS_PATH)
    entries = review_entries(items, recs, parts, rules, cards)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    review_html_path(split).write_text(render_review_html(entries, split))
    with review_csv_path(split).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for k, e in enumerate(entries, 1):
            o = old.get(e["item_id"], {})
            w.writerow({"n": k, "item_id": e["item_id"], "part": e["part"],
                        "human_correct": o.get("human_correct", ""),
                        "human_notes": o.get("human_notes", "")})
    kept = sum(bool(old.get(i, {}).get("human_correct")) for i in parts)
    return review_html_path(split), review_csv_path(split), kept
