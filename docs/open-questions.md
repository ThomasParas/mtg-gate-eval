# Open questions (spec §12): findings as of 2026-11-20

Researched from primary docs. Paper details come from abstracts and are not yet
verified on arxiv.org. Re-check before relying on anything marked *unverified*.

## 1. RulesGuru: usable only with permission (unresolved)
- Site moved to **rulesguru.org**. API: `GET https://rulesguru.org/api/questions/?json=<urlencoded JSON>`,
  rate limit 1 request / 2 s, no bulk dump, about 1,487 questions. Enumerate via `previousId` paging.
  Fields include `questionSimple`, `answerSimple`, `citedRules`, `includedCards`, `tags`, `level`.
- Terms (rulesguru.org/about): free for non-commercial use with attribution, **but not "for the
  development of machine learning models" without explicit permission**. Tuning gate thresholds on it
  arguably falls under that.
- **Action:** email admin@rulesguru.net for permission; never redistribute the question text.
  Until then, use the fallback eval set (official card rulings + CR examples), as the spec allows.

## 2. Jev: corrected API shape
- `POST https://api.typesafe.ai/v1/systemone`, `Authorization: Bearer $TYPESAFE_API_KEY`.
  Docs: docs.typesafe.ai (OpenAPI at api.typesafe.ai/openapi.json). jevtypesafeai.com looks
  unofficial; ignore it.
- The yes/no type is **`noul`**. `questions` is an **object keyed by name**, not a list:
  ```json
  {"model": "jev-1.14.0", "state": "<context>",
   "questions": {"correct": {"type": "noul", "instructions": "...",
                             "criteria": {"true": "...", "false": "..."}}}}
  ```
  Response: `answers.correct.noul` = P(yes); top-level `model` = resolved version string.
- Models: `jev-1.14.0` (current, 2026-10-14) and `jev-1.13.0`. Aliases move, so **pin explicitly**.
  64k context per request, 32k per question. Outputs are rounded to 2 decimals.
- Price $0.042 / 1M input tokens, output free. Rate limits are per org (console), with 429 / 529.
- Python SDK: `typesafe-sdk` (`typesafe_sdk.TypeSafeClient().system_one(...)`). Also on OpenRouter as
  `typesafe/jev-1.14` / `typesafe/jev-1.13`.

### Papers to read before interpreting results (spec §2)
- arXiv:2610.01006, a self-knowledge audit. Confidence fails as a missing-knowledge signal; an explicit
  "is the evidence sufficient?" noul works better. **This supports our pre-generation variant.**
- arXiv:2610.11392 (TypedBench): wording-sensitive and underconfident. **This motivates the §8 robustness check.**
- arXiv:2610.36311: point-estimate thresholds broke guarantees; Learn-then-Test held. Consider LTT for threshold selection.
- arXiv:2609.33209: P(X) + P(not X) ≠ 1 (mean gap 0.064). Consider asking both polarities.
- arXiv:2609.32160: an evidence audit with a 14-item evaluation checklist. Adopt it in the report.
- Also arXiv:2609.37647, 2609.35342, 2609.39496, 2611.00505.

## 3. Gate B logprobs: DeepInfra works, Anthropic doesn't
- DeepInfra OpenAI-compatible: `https://api.deepinfra.com/v1/openai/chat/completions`,
  `logprobs: true`, `top_logprobs` 1–20; path `choices[0].logprobs.content[0].top_logprobs[j]`.
- Per-model support is *unverified*: smoke-test each model and disable reasoning (`reasoning_effort: "none"`).
- Candidates: `meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` ($0.02/$0.04 per 1M tokens),
  `deepseek-ai/DeepSeek-V4-Flash-0731` ($0.06/$0.18, the model in the docs' logprobs example).
- Anthropic exposes no token logprobs (confirmed), so Claude is the generator and judge, not Gate B.

## 4. Data sources: implemented in `fetch-data`
- The CR TXT link is scraped from magic.wizards.com/en/rules (current: 20261106, effective 2026-11-06).
- Scryfall bulk files are now gzipped JSONL via `jsonl_download_uri`. Requires User-Agent + Accept
  headers; cache for at least 24 h.
