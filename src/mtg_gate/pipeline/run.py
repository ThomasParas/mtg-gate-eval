"""Baseline pipeline: resolve cards -> retrieve rules -> generate a cited answer."""

from __future__ import annotations

import re
import time
from dataclasses import replace
from pathlib import Path

from mtg_gate.data import CARDS_PATH, DATA_DIR, CardIndex
from mtg_gate.eval.dataset import EvalItem
from mtg_gate.llm import DEFAULT_MODEL, Budget, Skipped, structured_call

from .record import CardEvidence, DraftAnswer, PipelineRecord, RuleEvidence
from .resolve import resolve_cards
from .retrieve import Retriever

RECORDS_DIR = DATA_DIR / "records"

GEN_SYSTEM = """You are a Magic: The Gathering rules judge assistant. Answer the player's question
using the evidence provided (card Oracle text, official rulings, Comprehensive Rules excerpts)
and your knowledge of the rules. Cite Comprehensive Rules numbers (e.g. "702.19b") that support
the answer; cite only rule numbers you are confident exist. Give a short verdict first
(e.g. "Yes", "No", "2", "The active player"), then a concise explanation."""

GEN_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string"},
        "explanation": {"type": "string"},
        "cited_rules": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "explanation", "cited_rules"],
    "additionalProperties": False,
}

# v2: reason first, verdict last. The live audit (reports/live_audit.md) found many v1 drafts
# whose up-front verdict contradicted the conclusion their own explanation reached.
GEN_SYSTEM_V2 = """You are a Magic: The Gathering rules judge assistant. Answer the player's question
using the evidence provided (card Oracle text, official rulings, Comprehensive Rules excerpts)
and your knowledge of the rules. Cite Comprehensive Rules numbers (e.g. "702.19b") that support
the answer; cite only rule numbers you are confident exist. First write a concise explanation
that works through the rules to a conclusion. Then give the verdict: a short bottom line
(e.g. "Yes", "No", "2", "The active player") that states exactly the conclusion your
explanation reached, phrased as a direct answer to the question asked."""

GEN_SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "verdict": {"type": "string"},
        "cited_rules": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["explanation", "verdict", "cited_rules"],
    "additionalProperties": False,
}

PROMPTS = {"v1": (GEN_SYSTEM, GEN_SCHEMA), "v2": (GEN_SYSTEM_V2, GEN_SCHEMA_V2)}
# v2 became the default on 2026-12-10 (reports/live_v2.md). Records without a "prompt" in their
# meta predate the option and were drafted with v1.
DEFAULT_PROMPT = "v2"


def record_prompt(rec: PipelineRecord) -> str:
    return rec.meta.get("prompt", "v1")

# A verdict + explanation + citations is a few hundred tokens; 4k leaves room for thinking
# while capping a runaway at ~$0.04 instead of the ~$0.16 a 16k limit allowed in build-eval.
GEN_MAX_TOKENS = 4000

_RULE_NUM = re.compile(r"^\d{3}(\.\d+[a-z]?)?$")


class Pipeline:
    def __init__(self, k: int = 8, model: str = DEFAULT_MODEL, effort: str = "medium",
                 prompt: str = DEFAULT_PROMPT):
        if prompt not in PROMPTS:
            raise ValueError(f"unknown prompt version {prompt!r}; known: {sorted(PROMPTS)}")
        self.prompt = prompt
        self.cards = CardIndex.load(CARDS_PATH)
        self.retriever = Retriever()
        self.k, self.model, self.effort = k, model, effort

    def evidence(self, item: EvalItem) -> PipelineRecord:
        t0 = time.perf_counter()
        resolved = resolve_cards(item.question, self.cards)
        # Item-provided card names are trusted inputs too (spec §6: "cards (if given)").
        have = {c.oracle_id for c, _, _ in resolved}
        for name in item.cards:
            c = self.cards.resolve(name)
            if c and c.oracle_id not in have:
                resolved.append((c, name, 100.0))
                have.add(c.oracle_id)

        held = item.source_ref
        card_ev, visible_cards = [], []
        for c, text, score in resolved:
            kept = [r for r in c.rulings
                    if not (held["kind"] == "ruling" and r.comment == held["passage"])]
            # Card copy without the held-out ruling, so rule refs inside it don't leak either.
            visible_cards.append(replace(c, rulings=kept))
            card_ev.append(CardEvidence(c.name, c.type_line, c.oracle_text,
                                        [r.comment for r in kept], text, score))

        hits = self.retriever.retrieve(item.question, visible_cards, k=self.k)
        rules_ev = []
        for h in hits:
            ch = self.retriever.rules[h.rule_id]
            examples = [e for e in ch.examples
                        if not (held["kind"] == "cr_example" and e == held["passage"])]
            rules_ev.append(RuleEvidence(h.rule_id, "\n".join([ch.text, *examples]), h.via, h.score))

        return PipelineRecord(item.id, item.question, card_ev, rules_ev, None,
                              held_out=held,
                              meta={"k": self.k, "retrieval_ms": (time.perf_counter() - t0) * 1000})

    def answer(self, rec: PipelineRecord, budget: Budget) -> PipelineRecord:
        user = f"Question: {rec.question}\n\nEvidence:\n{rec.evidence_text()}"
        try:
            system, schema = PROMPTS[self.prompt]
            out = structured_call(system=system, user=user, schema=schema, budget=budget,
                                  model=self.model, effort=self.effort,
                                  max_tokens=GEN_MAX_TOKENS, est_output_tokens=1500)
        except Skipped as e:
            # No answer recorded; the report counts these instead of hiding them.
            rec.meta["generator"], rec.meta["cached"] = e.meta, e.cached
            rec.meta["skipped"] = e.meta["reason"]
            print(f"  [skipped] {rec.item_id}: {e.meta['reason']} ({e.meta['detail']})")
            return rec
        d = out["data"]
        cited = [c.strip().rstrip(".") for c in d["cited_rules"]]
        valid = [bool(_RULE_NUM.match(c)) and c in self.retriever.rules for c in cited]
        rec.draft = DraftAnswer(d["verdict"], d["explanation"], cited, valid)
        rec.meta["generator"] = out["meta"]
        rec.meta["cached"] = out["cached"]
        rec.meta["prompt"] = self.prompt
        return rec


def run(items: list[EvalItem], budget: Budget, out_path: Path, generate: bool = True,
        **kw) -> list[PipelineRecord]:
    pipe = Pipeline(**kw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    with out_path.open("w") as f:
        for i, item in enumerate(items, 1):
            rec = pipe.evidence(item)
            if generate:
                rec = pipe.answer(rec, budget)
                budget.item_done(paid=not rec.meta["cached"], remaining=len(items) - i)
            f.write(rec.to_json() + "\n")
            f.flush()
            recs.append(rec)
            if i % 10 == 0:
                print(f"  {i}/{len(items)}  {budget.summary()}")
    return recs
