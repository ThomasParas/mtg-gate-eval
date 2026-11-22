"""Cached, cost-tracked LLM calls with structured (JSON-schema) output.

Providers: Anthropic (``claude-*``) and DeepInfra's OpenAI-compatible endpoint
(``deepseek-ai/*``, used as an independent second judge). Both share the cache, the
spend ledger and every guard below.

Spend guardrails (all paid providers should go through ``Budget``):

1. **Per-run cap** (``--max-cost``): abort before a call that would exceed it.
2. **Project-wide cap** (``MTG_GATE_PROJECT_BUDGET_USD``, default $25): every
   paid call is appended to ``data/spend_ledger.jsonl``; a call is refused if the
   ledger total would pass the cap, no matter how many separate runs got there.
3. **Pilot projection**: after the first few paid items, the measured cost per
   item is projected over the remaining items; the run stops *before* spending
   the rest if the projection exceeds the per-run cap.
4. **Unknown prices refuse to run**: a model without a price entry raises
   instead of silently reporting "n/a" (the failure that hid the tau2 spend).

These protect only calls made through this module. The provider-side spend
limit (Anthropic Console / DeepInfra / TypeSafe dashboards) is the only cap that
also stops other tools using the same key.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.environ.get("MTG_GATE_DATA_DIR", "data"))
CACHE_DIR = DATA_DIR / "cache" / "anthropic"
LEDGER_PATH = DATA_DIR / "spend_ledger.jsonl"

# USD per 1M tokens (input, output). Thinking tokens bill as output.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # DeepInfra list prices read off deepinfra.com/models on 2026-11-20 (cached-input
    # discount ignored, so recorded costs are an upper bound).
    "deepseek-ai/DeepSeek-V4-Pro": (1.30, 2.60),
    "deepseek-ai/DeepSeek-V4-Flash": (0.09, 0.18),
    # Gate B (DeepInfra pricing page, 2026-11-20) and Gate A (TypeSafe: $0.042/M input,
    # output tokens free; docs.typesafe.ai, 2026-11-20).
    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": (0.02, 0.04),
    "deepseek-ai/DeepSeek-V4-Flash-0731": (0.06, 0.18),
    "Qwen/Qwen3.5-9B": (0.10, 0.15),
    "Qwen/Qwen3-14B": (0.12, 0.24),
    "jev-1.14.0": (0.042, 0.0),
}
DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
DEEPINFRA_FORMAT = "json_schema-strict-v2"

# Chosen by the user on 2026-11-20 (Sonnet ~$15 vs Opus ~$23 for the full fallback set).
DEFAULT_MODEL = "claude-sonnet-5-5"
PILOT_ITEMS = 5


class BudgetExceeded(RuntimeError):
    pass


class UnknownPrice(RuntimeError):
    pass


class Skipped(RuntimeError):
    """A billed call that produced no usable output (refusal, or ran out of max_tokens).
    The failure is cached, so reruns skip the item instead of paying for it again."""

    def __init__(self, msg: str, meta: dict, cached: bool):
        super().__init__(msg)
        self.meta, self.cached = meta, cached


class Refused(Skipped):
    pass


class Truncated(Skipped):
    pass


class Malformed(Skipped):
    """Billed reply that is not valid JSON for the schema (providers without enforced
    structured output)."""


_SKIP_CLS = {"refusal": Refused, "max_tokens": Truncated, "malformed": Malformed}


def provider(model: str) -> str:
    return "deepinfra" if model.startswith("deepseek-ai/") else "anthropic"


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICES:
        raise UnknownPrice(
            f"No price entry for {model!r}. Add it to PRICES in mtg_gate/llm.py before "
            f"running; refusing to spend money we can't measure.")
    pin, pout = PRICES[model]
    return input_tokens * pin / 1e6 + output_tokens * pout / 1e6


def project_budget_usd() -> float:
    return float(os.environ.get("MTG_GATE_PROJECT_BUDGET_USD", "25"))


def ledger_total(path: Path = LEDGER_PATH) -> float:
    if not path.exists():
        return 0.0
    return sum(json.loads(l)["cost_usd"] for l in path.open() if l.strip())


def ledger_summary(path: Path = LEDGER_PATH) -> dict:
    rows = [json.loads(l) for l in path.open() if l.strip()] if path.exists() else []
    by: dict[str, float] = {}
    for r in rows:
        k = f"{r['stage']} / {r['model']}"
        by[k] = by.get(k, 0.0) + r["cost_usd"]
    return {"total_usd": round(sum(by.values()), 4), "calls": len(rows),
            "project_cap_usd": project_budget_usd(), "by_stage_model": by}


@dataclass
class Budget:
    max_usd: float | None = None
    stage: str = "unspecified"
    ledger_path: Path = LEDGER_PATH
    spent_usd: float = 0.0
    calls: int = 0
    cache_hits: int = 0
    _paid_items: int = 0
    _projected: bool = False
    log: list[dict] = field(default_factory=list)

    def observed_per_call(self, model: str) -> float:
        """Mean real cost per call: this run's calls, else this model's ledger history."""
        if self.calls:
            return self.spent_usd / self.calls
        if self.ledger_path.exists():
            costs = [r["cost_usd"] for r in map(json.loads, self.ledger_path.open())
                     if r.get("model") == model]
            if costs:
                return sum(costs) / len(costs)
        return 0.0

    def check(self, estimate: float) -> None:
        if self.max_usd is not None and self.spent_usd + estimate > self.max_usd:
            raise BudgetExceeded(
                f"Next call (~${estimate:.4f}) would exceed --max-cost ${self.max_usd:.2f} "
                f"(spent ${self.spent_usd:.4f} on {self.calls} calls this run)")
        total, cap = ledger_total(self.ledger_path), project_budget_usd()
        if total + estimate > cap:
            raise BudgetExceeded(
                f"Project spend ${total:.2f} + ~${estimate:.4f} would pass the project cap "
                f"${cap:.2f} (MTG_GATE_PROJECT_BUDGET_USD). Raise it deliberately if intended.")

    def record(self, model: str, cost: float, meta: dict) -> None:
        self.spent_usd += cost
        self.calls += 1
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "stage": self.stage,
                                "model": model, "cost_usd": cost, **meta}) + "\n")

    def item_done(self, paid: bool, remaining: int) -> None:
        """Call after each item. After a few paid items, project the rest and stop early."""
        if paid:
            self._paid_items += 1
        if self._projected or self._paid_items < PILOT_ITEMS or self.max_usd is None:
            return
        self._projected = True
        per_item = self.spent_usd / self._paid_items
        projected = self.spent_usd + per_item * remaining
        print(f"  [pilot] measured ${per_item:.4f}/item over {self._paid_items} items; "
              f"projected run total ${projected:.2f} (cap ${self.max_usd:.2f})")
        if projected > self.max_usd:
            raise BudgetExceeded(
                f"Pilot projection ${projected:.2f} exceeds --max-cost ${self.max_usd:.2f}. "
                f"Stopped after spending ${self.spent_usd:.2f}; cached results are kept, so "
                f"rerunning with a higher --max-cost resumes without paying again.")

    def summary(self) -> str:
        return (f"{self.calls} API calls, {self.cache_hits} cache hits, "
                f"${self.spent_usd:.4f} spent this run, "
                f"${ledger_total(self.ledger_path):.2f} project total")


def _key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()
    return _client


def cache_path(*, system: str, user: str, schema: dict, model: str, effort: str,
               max_tokens: int = 16000) -> Path:
    """Where this exact request's response is (or would be) cached; lets callers estimate
    cost over uncached requests only."""
    payload = {"model": model, "effort": effort, "system": system, "user": user,
               "schema": schema, "max_tokens": max_tokens}
    if provider(model) == "deepinfra":
        # v1 used json_object (one pilot reply came back with the wrong keys); v2 uses
        # strict json_schema. Versioned so v1 results are never mixed in.
        payload["request_format"] = DEEPINFRA_FORMAT
    base = CACHE_DIR if provider(model) == "anthropic" else CACHE_DIR.parent / "deepinfra"
    return base / f"{_key(payload)}.json"


@dataclass
class _Reply:
    model: str
    request_id: str
    input_tokens: int
    output_tokens: int
    stop: str            # "ok" | "refusal" | "max_tokens"
    detail: str
    text: str


def _anthropic_request(system, user, schema, model, effort, max_tokens) -> _Reply:
    resp = _get_client().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    u = resp.usage
    stop = resp.stop_reason if resp.stop_reason in ("refusal", "max_tokens") else "ok"
    detail = (getattr(resp.stop_details, "category", None) or str(resp.stop_details)
              if stop == "refusal" else f"{u.output_tokens} output tokens")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return _Reply(resp.model, resp._request_id, u.input_tokens, u.output_tokens, stop,
                  detail, text)


_http = None


def _deepinfra_post(body: dict, url: str = DEEPINFRA_URL) -> dict:
    """POST to DeepInfra with a few retries on 429/5xx. The key is read from the
    environment and sent only in the Authorization header; it is never logged."""
    global _http
    import httpx
    key = os.environ.get("DEEPINFRA_API_KEY")
    if not key:
        raise RuntimeError("DEEPINFRA_API_KEY is not set (add it to .env).")
    if _http is None:
        _http = httpx.Client(timeout=180)
    for attempt in range(5):
        try:
            r = _http.post(url, json=body, headers={"Authorization": f"Bearer {key}"})
        except httpx.TransportError as e:   # connection reset, timeout, DNS: retry, then fail
            if attempt < 4:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"DeepInfra network error: {type(e).__name__}: {e}") from e
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code >= 400:  # body may describe the error; never echo the request
            raise RuntimeError(f"DeepInfra HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("unreachable")


def _deepinfra_request(system, user, schema, model, effort, max_tokens) -> _Reply:
    # Strict json_schema mode (DeepInfra constrains decoding to the schema), plus the schema
    # in the prompt as DeepInfra recommends; the reply is still validated by the caller.
    sys_full = (f"{system}\n\nRespond with ONLY a JSON object (no prose, no code fences) "
                f"matching this JSON schema:\n{json.dumps(schema)}")
    fmt = {"type": "json_schema",
           "json_schema": {"name": "response", "strict": True, "schema": schema}}
    d = _deepinfra_post({"model": model, "max_tokens": max_tokens, "temperature": 0,
                         "response_format": fmt,
                         "messages": [{"role": "system", "content": sys_full},
                                      {"role": "user", "content": user}]})
    ch, u = d["choices"][0], d.get("usage") or {}
    fin = ch.get("finish_reason")
    out_tok = int(u.get("completion_tokens", 0))
    stop = "max_tokens" if fin == "length" else "refusal" if fin == "content_filter" else "ok"
    return _Reply(d.get("model", model), d.get("id", ""), int(u.get("prompt_tokens", 0)),
                  out_tok, stop, f"finish_reason={fin}, {out_tok} output tokens",
                  ch["message"].get("content") or "")


def _validate(data, schema: dict) -> str | None:
    """Minimal check for the flat object schemas used here; returns a problem or None."""
    if not isinstance(data, dict):
        return "not an object"
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        if k not in data:
            return f"missing {k}"
    types = {"boolean": bool, "string": str, "integer": int, "number": (int, float),
             "array": list, "object": dict}
    for k, v in data.items():
        spec = props.get(k)
        if spec is None:
            if schema.get("additionalProperties") is False:
                return f"unexpected key {k}"
            continue
        t = types.get(spec.get("type"))
        if t and not isinstance(v, t):
            return f"{k} has wrong type"
        if "enum" in spec and v not in spec["enum"]:
            return f"{k}={v!r} not in enum"
    return None


def _parse_json(text: str):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    return json.loads(t[t.find("{"): t.rfind("}") + 1] if "{" in t else t)


def structured_call(*, system: str, user: str, schema: dict, budget: Budget,
                    model: str = DEFAULT_MODEL, effort: str = "medium",
                    max_tokens: int = 16000, est_output_tokens: int = 1500) -> dict:
    """Return ``{"data": <parsed JSON>, "meta": {...}, "cached": bool}``; cached on disk."""
    path = cache_path(system=system, user=user, schema=schema, model=model,
                      effort=effort, max_tokens=max_tokens)
    if path.exists():
        budget.cache_hits += 1
        hit = json.loads(path.read_text())
        if hit.get("skipped"):
            cls = _SKIP_CLS.get(hit["skipped"], Truncated)
            raise cls(f"Skipped ({hit['skipped']}, cached; request {hit['meta']['request_id']})",
                      hit["meta"], cached=True)
        return {**hit, "cached": True}

    # Static guesses under-estimate (thinking tokens, long outputs), so once real costs
    # exist, trust them: the estimate is the larger of the guess and the observed mean.
    est_in = (len(system) + len(user)) / 3.5
    guess = cost_usd(model, int(est_in), est_output_tokens)
    budget.check(max(guess, budget.observed_per_call(model)))

    request = _anthropic_request if provider(model) == "anthropic" else _deepinfra_request
    t0 = time.perf_counter()
    rep = request(system, user, schema, model, effort, max_tokens)
    latency_ms = (time.perf_counter() - t0) * 1000
    c = cost_usd(model, rep.input_tokens, rep.output_tokens)
    # Record spend before anything else can fail: refusals and max_tokens are still billed.
    budget.record(model, c, {"request_id": rep.request_id, "input_tokens": rep.input_tokens,
                             "output_tokens": rep.output_tokens})
    reason, detail, data = rep.stop, rep.detail, None
    if reason == "ok":
        try:
            data = _parse_json(rep.text)
            problem = _validate(data, schema)
        except (json.JSONDecodeError, ValueError) as e:
            problem = f"invalid JSON ({e})"
        if problem:
            reason, detail = "malformed", problem
    if reason != "ok":
        # No silent fallback to another model (that would confound the generator); cache
        # the failure so a rerun doesn't pay for it again, and let the caller skip the item.
        meta = {"model": rep.model, "request_id": rep.request_id, "cost_usd": c,
                "reason": reason, "detail": detail}
        if reason == "malformed":
            meta["raw_text"] = rep.text[:1000]   # model output only, for diagnosis
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"skipped": reason, "meta": meta}))
        raise _SKIP_CLS[reason](f"Skipped {reason} (request {rep.request_id}): {detail}",
                                meta, cached=False)

    out = {
        "data": data,
        "meta": {"model": rep.model, "request_id": rep.request_id, "effort": effort,
                 "input_tokens": rep.input_tokens, "output_tokens": rep.output_tokens,
                 "cost_usd": c, "latency_ms": latency_ms},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return {**out, "cached": False}
