"""Fallback eval set: questions derived from official sources (spec §4/§6).

RulesGuru needs explicit permission for ML use (see docs/open-questions.md),
so v1 derives questions from:
  * official Wizards rulings in Scryfall's rulings bulk (``source == "wotc"``)
  * ``Example:`` passages in the Comprehensive Rules

Each source passage is converted into a natural player question + short gold
answer by Claude. The source passage is recorded in ``source_ref`` and the
pipeline holds it out of the evidence for that item (otherwise the answer is
simply retrieved and the gate has nothing to discriminate).

Splits are fixed by a seeded hash of the item id (``dev`` / ``test``).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from mtg_gate.data import CARDS_PATH, DATA_DIR, RULES_PATH, CardIndex, load_chunks
from mtg_gate.data.rules import referenced_rule_ids
from mtg_gate.llm import Budget, Skipped, cache_path, structured_call

EVAL_DIR = DATA_DIR / "eval"
CANDIDATES_PATH = EVAL_DIR / "candidates.jsonl"
ITEMS_PATH = EVAL_DIR / "items.jsonl"
REFUSALS_PATH = EVAL_DIR / "skipped.jsonl"

SPLIT_SEED = "mtg-gate-v1"
DEV_FRACTION = 0.4

TOPICS = [
    "layers", "replacement_effects", "state_based_actions", "timing_priority",
    "stack_resolution", "triggered_abilities", "combat", "costs_and_mana",
    "zones_and_movement", "copy_effects", "targeting", "keywords",
    "multiplayer_commander", "card_types_subtypes", "other",
]

# Ruling comments about printing/legality rather than rules interactions.
_SKIP_MARKERS = ("is banned", "is legal", "printed", "Oracle text", "reprint", "erratum",
                 "errata", "Arena", "MTGO", "Magic Online", "collector number")


def split_for(item_id: str) -> str:
    h = int(hashlib.sha256(f"{SPLIT_SEED}:{item_id}".encode()).hexdigest()[:8], 16)
    return "dev" if h / 0xFFFFFFFF < DEV_FRACTION else "test"


def _h8(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:8]


@dataclass
class Candidate:
    cand_id: str
    kind: str                    # "ruling" | "cr_example"
    passage: str                 # the held-out source text
    context: str                 # surrounding text shown to the question writer
    cards: list[str] = field(default_factory=list)
    rule_id: str | None = None   # for cr_example
    oracle_id: str | None = None # for ruling


def sample_candidates(n_rulings: int = 240, n_examples: int = 120, seed: int = 7) -> list[Candidate]:
    rng = random.Random(seed)
    cards = CardIndex.load(CARDS_PATH)
    rules = load_chunks(RULES_PATH)

    pool: list[Candidate] = []
    for c in cards.cards:
        good = [r for r in c.rulings
                if r.source == "wotc" and 80 <= len(r.comment) <= 450
                and not any(m in r.comment for m in _SKIP_MARKERS)]
        if not good:
            continue
        r = rng.choice(good)  # at most one ruling per card
        ctx = f"Card: {c.name}\nType: {c.type_line}\nOracle text: {c.oracle_text}"
        pool.append(Candidate(f"ruling:{c.oracle_id}:{_h8(r.comment)}", "ruling", r.comment,
                              ctx, [c.name], oracle_id=c.oracle_id))
    rulings = rng.sample(pool, min(n_rulings, len(pool)))

    ex_pool: list[Candidate] = []
    for rid, ch in rules.items():
        for i, ex in enumerate(ch.examples):
            if len(ex) >= 80:
                ex_pool.append(Candidate(f"cr:{rid}:ex{i}", "cr_example", ex,
                                         f"Rule {rid}: {ch.text}", rule_id=rid))
    examples = rng.sample(ex_pool, min(n_examples, len(ex_pool)))
    return sorted(rulings + examples, key=lambda c: c.cand_id)


def write_candidates(cands: list[Candidate], path: Path = CANDIDATES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in cands:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_candidates(path: Path = CANDIDATES_PATH) -> list[Candidate]:
    return [Candidate(**json.loads(l)) for l in path.open()]


# ---------------------------------------------------------------- conversion

CONVERT_SYSTEM = """You write evaluation questions for a Magic: The Gathering rules assistant.

You get one official source passage (a Wizards ruling on a card, or an Example from the
Comprehensive Rules) plus context. Write ONE question a real player might ask whose correct
answer is fully determined by that passage.

Rules for the question:
- Describe a concrete game situation. Name any cards by their exact English card names.
- Do not quote or closely paraphrase the passage; the answerer will not see it.
- Prefer questions with a short verdict (yes/no, a number, a player, a zone, an ordering).
- Mark usable=false if the passage is not a rules interaction (e.g. flavor, deck-building
  trivia, purely restating the card's text) or cannot become an unambiguous question.

gold_answer: the short verdict (e.g. "Yes", "No", "2", "The active player"), then one sentence
of justification. gold_rules: Comprehensive Rules numbers clearly relevant, if any (may be empty).
topic: the single best category. difficulty: 1 = single-card reading, 2 = one interaction,
3 = multiple interacting rules or corner case."""

CONVERT_SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "gold_answer": {"type": "string"},
        "answer_type": {"type": "string", "enum": ["yes_no", "short"]},
        "gold_rules": {"type": "array", "items": {"type": "string"}},
        "topic": {"type": "string", "enum": TOPICS},
        "difficulty": {"type": "integer", "enum": [1, 2, 3]},
    },
    "required": ["usable", "question", "gold_answer", "answer_type", "gold_rules",
                 "topic", "difficulty"],
    "additionalProperties": False,
}


@dataclass
class EvalItem:
    id: str
    question: str
    cards: list[str]
    gold_answer: str
    answer_type: str
    gold_rules: list[str]
    topic: str
    difficulty: int
    source: str                 # "scryfall_ruling" | "cr_example"
    source_ref: dict            # held out from evidence for this item
    split: str
    generator_meta: dict


def convert_prompt(c: Candidate) -> str:
    label = "Wizards ruling" if c.kind == "ruling" else "Comprehensive Rules example"
    return f"Context:\n{c.context}\n\nSource passage ({label}):\n{c.passage}"


def uncached(cands: list[Candidate], model: str, effort: str = "medium") -> list[Candidate]:
    """Candidates whose conversion isn't cached yet (only these cost money)."""
    return [c for c in cands if not cache_path(system=CONVERT_SYSTEM, user=convert_prompt(c),
                                               schema=CONVERT_SCHEMA, model=model,
                                               effort=effort).exists()]


def convert(cands: list[Candidate], budget: Budget, model: str, effort: str = "medium") -> list[EvalItem]:
    rules = load_chunks(RULES_PATH)
    items: list[EvalItem] = []
    refusals: list[dict] = []
    for n, c in enumerate(cands, 1):
        user = convert_prompt(c)
        try:
            out = structured_call(system=CONVERT_SYSTEM, user=user, schema=CONVERT_SCHEMA,
                                  budget=budget, model=model, effort=effort, est_output_tokens=800)
        except Skipped as e:
            budget.item_done(paid=not e.cached, remaining=len(cands) - n)
            refusals.append({"cand_id": c.cand_id, "kind": c.kind, **e.meta})
            print(f"  [skipped] {c.cand_id}: {e.meta['reason']} ({e.meta['detail']})")
            continue
        budget.item_done(paid=not out["cached"], remaining=len(cands) - n)
        d = out["data"]
        if not d["usable"]:
            continue
        gold_rules = [r for r in d["gold_rules"] if r in rules]
        if c.rule_id and c.rule_id not in gold_rules:
            gold_rules.insert(0, c.rule_id)
        gold_rules += [r for r in referenced_rule_ids(c.passage, rules) if r not in gold_rules]
        items.append(EvalItem(
            id=c.cand_id, question=d["question"], cards=c.cards,
            gold_answer=d["gold_answer"], answer_type=d["answer_type"], gold_rules=gold_rules,
            topic=d["topic"], difficulty=d["difficulty"],
            source="scryfall_ruling" if c.kind == "ruling" else "cr_example",
            source_ref={"kind": c.kind, "passage": c.passage, "rule_id": c.rule_id,
                        "oracle_id": c.oracle_id},
            split=split_for(c.cand_id), generator_meta=out["meta"]))
    REFUSALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFUSALS_PATH.write_text("".join(json.dumps(r) + "\n" for r in refusals))
    return items


def write_items(items: list[EvalItem], path: Path = ITEMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def live_items() -> list[EvalItem]:
    """The live split: judge-answered player questions (see eval/live_source.py). Nothing
    is held out of the evidence; the judge's written answer is both the gold answer and
    the authoritative source. tune/holdout membership is in generator_meta."""
    import re

    from mtg_gate.eval.live_source import SET_PATH
    out = []
    for l in SET_PATH.open():
        r = json.loads(l)
        out.append(EvalItem(
            id=r["id"], question=r["question"], cards=r["cards"], gold_answer=r["reference"],
            answer_type="free", gold_rules=sorted(set(re.findall(r"\b\d{3}\.\d+[a-z]?\b",
                                                                  r["reference"]))),
            topic=r["topic"], difficulty=0, source="live",
            source_ref={"kind": "judge_answer", "passage": r["reference"]}, split="live",
            generator_meta={"live_split": r["split"], "article": r["article"],
                            "published": r["published"]}))
    return out


def load_items(path: Path = ITEMS_PATH, split: str | None = None) -> list[EvalItem]:
    if split == "live":
        return live_items()
    items = [EvalItem(**json.loads(l)) for l in path.open()]
    return [i for i in items if split is None or i.split == split]
