"""Reference gates (spec §7 "Always include"): no-gate, random, oracle."""

from __future__ import annotations

import hashlib

from mtg_gate.gates.base import GateResult
from mtg_gate.pipeline.record import PipelineRecord


class NoGate:
    """Always answer: p_correct = 1 for every item (coverage is always 100%)."""
    name = "nogate"
    model = None

    def score(self, record: PipelineRecord) -> GateResult:
        return GateResult(1.0, 0.0, 0.0, {})


class RandomGate:
    """Sanity baseline: a uniform score that is deterministic per (seed, item)."""
    name = "random"
    model = None

    def __init__(self, seed: int = 20261120):
        self.seed = seed

    def score(self, record: PipelineRecord) -> GateResult:
        h = hashlib.sha256(f"{self.seed}:{record.item_id}".encode()).digest()
        return GateResult(int.from_bytes(h[:8], "big") / 2**64, 0.0, 0.0, {"seed": self.seed})


class OracleGate:
    """Upper bound: reads the correctness label (1 if correct, else 0)."""
    name = "oracle"
    model = None

    def __init__(self, labels: dict[str, bool]):
        self.labels = labels

    def score(self, record: PipelineRecord) -> GateResult:
        return GateResult(float(self.labels[record.item_id]), 0.0, 0.0, {})
