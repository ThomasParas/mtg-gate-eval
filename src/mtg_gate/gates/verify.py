"""Verifier gate: a different, stronger LLM re-derives the answer and checks the draft.

Why: on live v2 drafts most wrong answers are *reproducible* — 34 of 46 reach the same
conclusion under prompt v1 and v2 (reports/live_disagreement.md) — so re-asking the drafting
model can't expose them. The verifier is a different model, sees exactly what Jev sees
(question, retrieved evidence, draft; never the gold answer), and must work the rules out
itself before judging the draft. It reasons internally (adaptive thinking at the given
effort); the output carries only its own conclusion, a short rationale, a verdict and a
probability. verify-v1 asked for a written step-by-step "analysis" field and Opus 5.5
refused every call ("reasoning_extraction", 2026-12-10), so that is not requested.

``p_correct`` is the verifier's stated probability that the draft's conclusion is right,
clamped to [0, 1]. Calls go through ``llm.structured_call``: cached on disk, budget-checked,
recorded in the spend ledger; a refusal / truncation / malformed reply is a ``GateError`` so
the item is skipped (and the cached failure costs nothing on rerun).

Caveat for evaluation: the verifier model may also be one of the label judges (Opus is the
primary judge). Its agreement with that judge's labels is then inflated by shared blind
spots, so score it against the *other* judge too (``live-verify`` prints both).
"""

from __future__ import annotations

from mtg_gate import llm
from mtg_gate.gates.base import GateError, GateResult, gate_context
from mtg_gate.llm import Budget, Skipped
from mtg_gate.pipeline.record import PipelineRecord

VERIFY_MODEL = "claude-opus-5-5"
VERIFY_EFFORT = "medium"
VERIFY_MAX_TOKENS = 8000
VERIFY_VERSION = "verify-v2"

SYSTEM = """You are a certified Magic: The Gathering rules judge reviewing someone else's answer.

You are given a rules question, rules text retrieved for it (it may be incomplete or
partly irrelevant; you may rely on your own knowledge of the current Comprehensive Rules and
card Oracle text), and a DRAFT answer (a short verdict and an explanation).

Decide the right answer yourself before relying on the draft, and check the draft's key
rules claims. Then report:
- own_conclusion: your own bottom-line answer to the question, in one or two sentences.
- rationale: one or two sentences on the rule that decides it and where the draft goes
  right or wrong.
- draft_verdict: "correct" if the draft's bottom line matches the right answer and does not
  rest on a false central rules claim; "incorrect" if it does not; "unsure" only if the
  question cannot be settled from the rules (e.g. missing card text you do not know).
  If the draft's verdict and explanation contradict each other, it is incorrect.
- p_correct: your probability (0 to 1) that the draft's bottom-line answer is correct.
  Be calibrated: use values near 0 or 1 only when you are sure."""

SCHEMA = {
    "type": "object",
    "properties": {
        "own_conclusion": {"type": "string"},
        "rationale": {"type": "string"},
        "draft_verdict": {"type": "string", "enum": ["correct", "incorrect", "unsure"]},
        "p_correct": {"type": "number"},
    },
    "required": ["own_conclusion", "rationale", "draft_verdict", "p_correct"],
    "additionalProperties": False,
}


def gate_name(model: str) -> str:
    """Score-file name per verifier model: ``verify-opus-5-5``, ``verify-deepseek-v4-pro``."""
    tail = model.split("/")[-1].lower()
    return "verify-" + tail.removeprefix("claude-")


def user_prompt(rec: PipelineRecord) -> str:
    return gate_context(rec, "post")


class VerifierGate:
    calls_per_item = 1

    def __init__(self, budget: Budget, model: str = VERIFY_MODEL, effort: str = VERIFY_EFFORT):
        self.budget, self.model, self.effort = budget, model, effort
        self.name = gate_name(model)
        self.model_version = model

    def _kw(self, rec: PipelineRecord) -> dict:
        return dict(system=SYSTEM, user=user_prompt(rec), schema=SCHEMA, model=self.model,
                    effort=self.effort, max_tokens=VERIFY_MAX_TOKENS)

    def is_cached(self, rec: PipelineRecord) -> bool:
        return llm.cache_path(**self._kw(rec)).exists()

    def score(self, rec: PipelineRecord) -> GateResult:
        if rec.draft is None:
            raise GateError(f"{rec.item_id}: no draft to verify")
        try:
            r = llm.structured_call(**self._kw(rec), budget=self.budget, est_output_tokens=1200)
        except Skipped as e:
            raise GateError(f"{rec.item_id}: verifier skipped ({e})") from e
        d, m = r["data"], r["meta"]
        p = min(max(float(d["p_correct"]), 0.0), 1.0)
        self.model_version = m.get("model", self.model)
        return GateResult(p, m.get("latency_ms", 0.0),
                          0.0 if r["cached"] else m.get("cost_usd"),
                          {"draft_verdict": d["draft_verdict"],
                           "own_conclusion": d["own_conclusion"], "rationale": d["rationale"],
                           "model": self.model_version, "request_id": m.get("request_id"),
                           "output_tokens": m.get("output_tokens"), "cached": r["cached"],
                           "version": VERIFY_VERSION})
