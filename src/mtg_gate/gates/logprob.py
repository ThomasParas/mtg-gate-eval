"""Gate B (spec §7): a small LLM's probability of answering "Yes" vs "No", normalized over
the two.

Method (forced-choice scoring). DeepInfra's chat endpoint accepts ``top_logprobs`` but, as of
2026-11-20, never returns alternatives (6 probes on 3 models, including DeepInfra's own
documented example), so the one-token chat approach cannot see P(No). Instead each answer is
*scored*: the legacy completions endpoint with ``echo: true`` returns the log-probability of
every prompt token, so we send the chat-templated prompt ending in "Yes", then again ending
in "No", and read log P(answer | prompt) from the answer's tokens (located by text offset,
so a multi-token answer is summed correctly). Then

    p_correct = P(Yes) / (P(Yes) + P(No))

which is exactly the spec's normalization, at two calls per item. The template is applied by
hand (for Qwen, with thinking disabled; it otherwise reasons before answering).

The raw normalized probability is the gate's p_correct; Platt scaling fit on dev only is
applied in the results stage.
"""

from __future__ import annotations

import math
import time

from mtg_gate import llm
from mtg_gate.gates.base import (GATE_QUESTION, GateError, GateResult, cache_get,
                                 cache_put, gate_context)
from mtg_gate.llm import Budget, cost_usd
from mtg_gate.pipeline.record import PipelineRecord

COMPLETIONS_URL = "https://api.deepinfra.com/v1/openai/completions"
# Llama 3.1 8B Turbo is the model of record: dev scored cleanly with it on 2026-11-21.
# Qwen3.5-9B echo scoring works on short prompts but DeepInfra returned HTTP 500/429 on most
# real-length gate prompts (2026-11-20/21). Qwen3-14B, Qwen2.5-7B and Gemma-3-12B return no
# echo log-probabilities; DeepSeek-V4-Flash rejects echo.
LOGPROB_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
ANSWERS = ("Yes", "No")

SYSTEM = ("You are a strict checker for Magic: The Gathering rules answers. Read the "
          "question, the evidence, and (if given) the draft answer, then answer the final "
          "question with exactly one word: Yes or No.")

# Chat templates applied by hand (the completions endpoint takes raw text). The assistant
# turn opens with an empty think block, i.e. thinking disabled.
_CHATML_NO_THINK = ("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}"
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
_LLAMA3 = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
           "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
           "<|start_header_id|>assistant<|end_header_id|>\n\n")
TEMPLATES = {
    "Qwen/Qwen3-14B": _CHATML_NO_THINK,
    "Qwen/Qwen3.5-9B": ("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}"
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    # Llama 3.1: echo log-probs verified on DeepInfra 2026-11-21 (no thinking mode to disable).
    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": _LLAMA3,
}


class NoEchoLogprobs(RuntimeError):
    """The model returned no prompt log-probabilities for an echo request (seen with
    Qwen/Qwen3-14B on DeepInfra, 2026-11-20), so it cannot be used for this gate."""


def prompt(rec: PipelineRecord, variant: str) -> str:
    return f"{gate_context(rec, variant)}\n\n{GATE_QUESTION[variant]}\nAnswer Yes or No."


def answer_logprob(lp: dict, start: int, end: int) -> float:
    """Sum of token log-probs for tokens whose text offset lies in [start, end)."""
    offs, tl = lp["text_offset"], lp["token_logprobs"]
    picked = [x for o, x in zip(offs, tl) if start <= o < end]
    if not picked or any(x is None for x in picked):
        raise ValueError(f"no scored tokens in [{start}, {end})")
    return float(sum(picked))


def normalize(lp_yes: float, lp_no: float) -> float:
    m = max(lp_yes, lp_no)
    py, pn = math.exp(lp_yes - m), math.exp(lp_no - m)
    return py / (py + pn)


class LogprobGate:
    name = "logprob"
    calls_per_item = 2

    def __init__(self, variant: str, budget: Budget, model: str = LOGPROB_MODEL):
        if model not in TEMPLATES:
            raise ValueError(f"No chat template for {model!r}; add one to TEMPLATES.")
        self.variant, self.budget, self.model = variant, budget, model
        self.model_version = model

    def prefix(self, rec: PipelineRecord) -> str:
        return TEMPLATES[self.model].format(system=SYSTEM, user=prompt(rec, self.variant))

    def request(self, rec: PipelineRecord, answer: str) -> dict:
        return {"model": self.model, "prompt": self.prefix(rec) + answer, "echo": True,
                "logprobs": 1, "max_tokens": 1, "temperature": 0}

    def is_cached(self, rec: PipelineRecord) -> bool:
        return all(cache_get("logprob-echo", self.request(rec, a)) for a in ANSWERS)

    def _score_answer(self, rec: PipelineRecord, answer: str) -> tuple[dict, bool]:
        body = self.request(rec, answer)
        hit = cache_get("logprob-echo", body)
        if hit is not None:
            return hit, True
        est = cost_usd(self.model, len(body["prompt"]) // 3, 1)
        self.budget.check(max(est, self.budget.observed_per_call(self.model)))
        t0 = time.perf_counter()
        try:
            d = llm._deepinfra_post(body, url=COMPLETIONS_URL)
        except RuntimeError as e:
            raise GateError(f"{rec.item_id} ({answer}): {e}") from e
        lat = (time.perf_counter() - t0) * 1000
        u = d.get("usage") or {}
        c = cost_usd(self.model, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)))
        self.budget.record(self.model, c, {"request_id": d.get("id", ""),
                                           "input_tokens": u.get("prompt_tokens"),
                                           "output_tokens": u.get("completion_tokens")})
        start = len(self.prefix(rec))
        lpd = d["choices"][0].get("logprobs")
        if not lpd or not lpd.get("token_logprobs"):
            raise NoEchoLogprobs(f"{self.model} returned no echo log-probabilities; it can't "
                                 f"be used for Gate B (pick another with --logprob-model).")
        lp = answer_logprob(lpd, start, start + len(answer))
        hit = {"model": d.get("model", self.model), "request_id": d.get("id", ""),
               "logprob": lp, "usage": u, "cost_usd": c, "latency_ms": lat}
        cache_put("logprob-echo", body, hit)
        return hit, False

    def score(self, rec: PipelineRecord) -> GateResult:
        (hy, cy), (hn, cn) = (self._score_answer(rec, a) for a in ANSWERS)
        p = normalize(hy["logprob"], hn["logprob"])
        self.model_version = hy["model"]
        return GateResult(p, hy["latency_ms"] + hn["latency_ms"], hy["cost_usd"] + hn["cost_usd"],
                          {"lp_yes": hy["logprob"], "lp_no": hn["logprob"],
                           "yes_no_mass": math.exp(hy["logprob"]) + math.exp(hn["logprob"]),
                           "model": hy["model"], "request_ids": [hy["request_id"], hn["request_id"]],
                           "cached": cy and cn})
