"""The structured record the pipeline emits and every gate consumes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CardEvidence:
    name: str
    type_line: str
    oracle_text: str
    rulings: list[str]
    matched_text: str
    match_score: float


@dataclass
class RuleEvidence:
    rule_id: str
    text: str
    via: str
    score: float


@dataclass
class DraftAnswer:
    verdict: str
    explanation: str
    cited_rules: list[str]
    cited_rules_valid: list[bool]


@dataclass
class PipelineRecord:
    item_id: str
    question: str
    cards: list[CardEvidence]
    rules: list[RuleEvidence]
    draft: DraftAnswer | None
    held_out: dict                      # source passage removed from evidence
    meta: dict = field(default_factory=dict)

    def evidence_text(self, max_rulings: int = 8) -> str:
        """Canonical evidence rendering, shared by the generator and all gates."""
        parts = []
        for c in self.cards:
            parts.append(f"[Card] {c.name} ({c.type_line})\n{c.oracle_text}")
            for r in c.rulings[:max_rulings]:
                parts.append(f"[Ruling: {c.name}] {r}")
        for r in self.rules:
            parts.append(f"[CR {r.rule_id}] {r.text}")
        return "\n\n".join(parts)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> PipelineRecord:
        return cls(
            item_id=d["item_id"], question=d["question"],
            cards=[CardEvidence(**c) for c in d["cards"]],
            rules=[RuleEvidence(**r) for r in d["rules"]],
            draft=DraftAnswer(**d["draft"]) if d["draft"] else None,
            held_out=d["held_out"], meta=d.get("meta", {}))


def load_records(path: Path) -> list[PipelineRecord]:
    return [PipelineRecord.from_dict(json.loads(l)) for l in path.open()]
