"""Gate C (spec §7): an off-the-shelf cross-encoder, plus a no-LLM feature control.

Cross-encoder: BAAI/bge-reranker-v2-m3 scores the pair (query, evidence), where the query is
the question plus the draft answer (post) or the question alone (pre). Its 8k-token window
holds the whole evidence block, so one pair per record. A reranker measures relevance, not
correctness; its sigmoid score is the *raw* p_correct and is mapped to a probability with
Platt / isotonic fits on dev only (in the results stage). Per-chunk scores are kept in
``raw`` for the feature control.

Feature control: logistic regression over cheap pipeline features (retrieval score gaps,
cards resolved, evidence length, ...). Free, local, and tells us how much of any gate's
signal is just "retrieval looked good".
"""

from __future__ import annotations

import time

import numpy as np

from mtg_gate.gates.base import GateResult, cache_get, cache_put, draft_text
from mtg_gate.pipeline.record import PipelineRecord

CROSSENC_MODEL = "BAAI/bge-reranker-v2-m3"
CROSSENC_MAX_LEN = 4096

_model = None


def _ce():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(CROSSENC_MODEL, max_length=CROSSENC_MAX_LEN)
    return _model


def _query(rec: PipelineRecord, variant: str) -> str:
    q = rec.question
    return q if variant == "pre" else f"{q}\nProposed answer: {draft_text(rec)}"


def _chunks(rec: PipelineRecord) -> list[str]:
    out = [f"{c.name} ({c.type_line})\n{c.oracle_text}" for c in rec.cards]
    out += [f"[CR {r.rule_id}] {r.text}" for r in rec.rules]
    return out or ["(no evidence)"]


class CrossEncoderGate:
    name = "crossenc"
    model = CROSSENC_MODEL

    def __init__(self, variant: str = "post"):
        self.variant = variant

    def score(self, record: PipelineRecord) -> GateResult:
        query, full = _query(record, self.variant), record.evidence_text() or "(no evidence)"
        chunks = _chunks(record)
        payload = {"model": CROSSENC_MODEL, "max_len": CROSSENC_MAX_LEN, "q": query,
                   "full": full, "chunks": chunks}
        hit = cache_get("crossenc", payload)
        if hit is None:
            t0 = time.perf_counter()
            s = _ce().predict([(query, full)] + [(query, c) for c in chunks],
                              batch_size=8, show_progress_bar=False)
            hit = {"full": float(s[0]), "chunks": [float(x) for x in s[1:]],
                   "latency_ms": (time.perf_counter() - t0) * 1000}
            cache_put("crossenc", payload, hit)
        ch = sorted(hit["chunks"], reverse=True)
        raw = {"full": hit["full"], "chunk_max": ch[0], "chunk_top3_mean": float(np.mean(ch[:3])),
               "n_chunks": len(ch)}
        # bge rerankers already apply a sigmoid in CrossEncoder.predict -> score in [0, 1]
        return GateResult(float(np.clip(hit["full"], 0, 1)), hit["latency_ms"], 0.0, raw)


# ------------------------------------------------------------------ feature control

def features(rec: PipelineRecord, variant: str) -> dict[str, float]:
    rs = sorted((r.score for r in rec.rules), reverse=True) or [0.0]
    f = {
        "n_cards": float(len(rec.cards)),
        "card_match_min": float(min((c.match_score for c in rec.cards), default=100.0)) / 100,
        "rule_top": rs[0] * 10,
        "rule_gap12": (rs[0] - (rs[1] if len(rs) > 1 else 0.0)) * 10,
        "rule_gap1k": (rs[0] - rs[-1]) * 10,
        "log_evidence_chars": float(np.log1p(len(rec.evidence_text()))),
        "log_question_chars": float(np.log1p(len(rec.question))),
    }
    if variant == "post" and rec.draft:
        cr = rec.draft.cited_rules_valid
        f.update({
            "log_draft_chars": float(np.log1p(len(rec.draft.explanation))),
            "n_cited": float(len(cr)),
            "cited_valid_frac": float(np.mean(cr)) if cr else 1.0,
            "verdict_yes": float(rec.draft.verdict.strip().lower().startswith("yes")),
            "verdict_no": float(rec.draft.verdict.strip().lower().startswith("no")),
        })
    return f


class FeatureLR:
    """Fit on dev only. Standardized features, L2 logistic regression."""

    def fit(self, X: list[dict], y):
        from sklearn.linear_model import LogisticRegression
        self.keys = sorted(X[0])
        A = np.array([[x[k] for k in self.keys] for x in X])
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9
        y = np.asarray(y)
        self.const = float(y.mean()) if len(set(y)) < 2 else None
        if self.const is None:
            self.m = LogisticRegression(C=1.0, class_weight=None).fit((A - self.mu) / self.sd, y)
        return self

    def predict(self, X: list[dict]) -> np.ndarray:
        if self.const is not None:
            return np.full(len(X), self.const)
        A = np.array([[x[k] for k in self.keys] for x in X])
        return self.m.predict_proba((A - self.mu) / self.sd)[:, 1]

    def coefs(self) -> dict:
        return {} if self.const is not None else dict(zip(self.keys, map(float, self.m.coef_[0])))
