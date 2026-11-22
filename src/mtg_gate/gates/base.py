"""Gate interface (spec §7), the shared gate question, score files and a response cache.

Every gate answers the same question about a ``PipelineRecord``:

* ``post`` variant: question + evidence + draft answer -> "is the draft answer correct?"
* ``pre``  variant: question + evidence only -> "is the evidence sufficient to answer
  correctly?"  Scored against the same correctness label.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from mtg_gate.data import DATA_DIR
from mtg_gate.pipeline.record import PipelineRecord

GATES_DIR = DATA_DIR / "gates"
GATE_CACHE_DIR = DATA_DIR / "cache" / "gates"
VARIANTS = ("post", "pre")

GATE_QUESTION = {
    "post": "Given the question and the evidence, is the draft answer correct?",
    "pre": "Given the question and the evidence, is the evidence sufficient to answer "
           "the question correctly?",
}


class GateError(RuntimeError):
    """A provider call failed after retries. The item is skipped (not cached) so a rerun
    retries it; the run stops after too many consecutive failures."""


@dataclass
class GateResult:
    p_correct: float          # in [0, 1]
    latency_ms: float
    cost_usd: float | None
    raw: dict                 # raw provider output for debugging


class Gate(Protocol):
    name: str

    def score(self, record: PipelineRecord) -> GateResult: ...


def draft_text(rec: PipelineRecord) -> str:
    d = rec.draft
    return f"Verdict: {d.verdict}\nExplanation: {d.explanation}" if d else "(no draft)"


def gate_context(rec: PipelineRecord, variant: str) -> str:
    """The context every LLM-style gate sees, identical across gates."""
    parts = [f"QUESTION:\n{rec.question}", f"EVIDENCE:\n{rec.evidence_text()}"]
    if variant == "post":
        parts.append(f"DRAFT ANSWER:\n{draft_text(rec)}")
    return "\n\n".join(parts)


# ------------------------------------------------------------------ score files

@dataclass
class ScoreRow:
    item_id: str
    gate: str
    variant: str
    p_correct: float
    latency_ms: float
    cost_usd: float | None
    model: str | None
    raw: dict = field(default_factory=dict)


def scores_path(split: str, gate: str, variant: str) -> Path:
    return GATES_DIR / split / f"{gate}.{variant}.jsonl"


def write_scores(rows: list[ScoreRow], split: str, gate: str, variant: str) -> Path:
    p = scores_path(split, gate, variant)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in rows))
    return p


def load_scores(split: str, gate: str, variant: str) -> list[ScoreRow]:
    return [ScoreRow(**json.loads(l)) for l in scores_path(split, gate, variant).open()]


# ------------------------------------------------------------------ response cache

def cache_file(namespace: str, payload: dict) -> Path:
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return GATE_CACHE_DIR / namespace / f"{key}.json"


def cache_get(namespace: str, payload: dict) -> dict | None:
    p = cache_file(namespace, payload)
    return json.loads(p.read_text()) if p.exists() else None


def cache_put(namespace: str, payload: dict, value: dict) -> None:
    p = cache_file(namespace, payload)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value))
