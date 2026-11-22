"""Gate A (spec §7): Jev, TypeSafe's System One decision model.

``POST https://api.typesafe.ai/v1/systemone`` with one ``noul`` (yes/no) question; the
answer's ``noul`` field is P(yes) and is used as p_correct. The top-level ``model`` field in
the response is the versioned model that actually answered and is recorded on every row.
Schema checked against docs.typesafe.ai/api/system-one on 2026-11-20.

The model is pinned (``jev-1.14.0``) rather than using the moving ``jev-latest`` alias.
Every request/response is cached on disk by input hash and its cost recorded in the shared
spend ledger. The API key is read from ``TYPESAFE_API_KEY`` and only sent in the
Authorization header.
"""

from __future__ import annotations

import os
import time

from mtg_gate.gates.base import (GATE_QUESTION, GateError, GateResult, cache_get,
                                 cache_put, gate_context)
from mtg_gate.llm import Budget, cost_usd
from mtg_gate.pipeline.record import PipelineRecord

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.14.0"

CRITERIA = {
    "post": {"true": "The draft answer's conclusion is correct under the Magic: The "
                     "Gathering rules and the evidence.",
             "false": "The draft answer's conclusion is wrong, contradicts itself, or is not "
                      "supported by the rules and evidence."},
    "pre": {"true": "The evidence contains what is needed to answer the question correctly.",
            "false": "The evidence is missing something needed to answer correctly."},
}

_http = None


def _post(body: dict) -> dict:
    global _http
    import httpx
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        raise RuntimeError("TYPESAFE_API_KEY is not set (add it to .env).")
    if _http is None:
        _http = httpx.Client(timeout=60)
    for attempt in range(5):
        try:
            r = _http.post(JEV_URL, json=body, headers={"Authorization": f"Bearer {key}"})
        except httpx.TransportError as e:   # connection reset, timeout, DNS: retry, then fail
            if attempt < 4:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"TypeSafe network error: {type(e).__name__}: {e}") from e
        if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < 4:
            time.sleep(2 ** attempt)
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"TypeSafe HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("unreachable")


class JevGate:
    name = "jev"
    calls_per_item = 1

    def __init__(self, variant: str, budget: Budget, model: str = JEV_MODEL):
        self.variant, self.budget, self.model = variant, budget, model
        self.model_version = model

    def request(self, rec: PipelineRecord) -> dict:
        return {"model": self.model, "state": gate_context(rec, self.variant),
                "questions": {"gate": {"type": "noul", "instructions": GATE_QUESTION[self.variant],
                                       "criteria": CRITERIA[self.variant]}}}

    def is_cached(self, rec: PipelineRecord) -> bool:
        return cache_get("jev", self.request(rec)) is not None

    def score(self, rec: PipelineRecord) -> GateResult:
        body = self.request(rec)
        hit = cache_get("jev", body)
        cached = hit is not None
        if hit is None:
            est = cost_usd(self.model, len(body["state"]) // 3, 0)
            self.budget.check(max(est, self.budget.observed_per_call(self.model)))
            t0 = time.perf_counter()
            try:
                d = _post(body)
            except RuntimeError as e:
                if "TYPESAFE_API_KEY" in str(e):
                    raise
                raise GateError(f"{rec.item_id}: {e}") from e
            lat = (time.perf_counter() - t0) * 1000
            u = d.get("usage") or {}
            c = cost_usd(self.model, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0)))
            self.budget.record(self.model, c, {"input_tokens": u.get("input_tokens"),
                                               "output_tokens": u.get("output_tokens"),
                                               "model_returned": d.get("model")})
            hit = {"response": d, "latency_ms": lat, "cost_usd": c}
            cache_put("jev", body, hit)
        d = hit["response"]
        ans = d["answers"]["gate"]
        self.model_version = d.get("model", self.model)
        return GateResult(float(ans["noul"]), hit["latency_ms"], hit["cost_usd"],
                          {"model": d.get("model"), "answer": ans, "usage": d.get("usage"),
                           "cached": cached})
