# mtg-gate-eval

Evaluation harness comparing abstention gates for Magic: The Gathering rules
question answering. A gate reads a rules question plus the pipeline's retrieved
evidence (and optionally its draft answer) and outputs `P(answer is correct)`;
the system answers above a threshold and escalates otherwise.

Gates compared: **Jev** (TypeSafe AI decision model), a **small LLM with token
log-probabilities**, and a **cross-encoder** with post-hoc calibration, plus
random / oracle / no-gate baselines. See `../mtg-abstention-gate-experiment.md`
for the full spec.

## Setup

```bash
uv venv --python 3.13 && uv pip install -e ".[dev]"
cp .env.example .env   # fill in keys; never commit .env
```

## Stages

Each stage caches its output under `data/` (gitignored) and can run on its own.

| Command | Status | Output |
|---|---|---|
| `mtg-gate fetch-data` | done | `data/raw/` downloads + `manifest.json`; `data/processed/{rules,cards}.jsonl`, `meta.json` |
| `mtg-gate build-index` | done | `data/index/` (bge-small embeddings; BM25 rebuilt at load) |
| `mtg-gate build-eval` | done (needs `ANTHROPIC_API_KEY`) | `data/eval/{candidates,items}.jsonl`, fallback set from Wizards rulings + CR examples |
| `mtg-gate run-pipeline` | done (needs `ANTHROPIC_API_KEY`; `--no-generate` works offline; `--prompt v2` default, refuses to overwrite drafts made with another prompt) | `data/records/<split>.jsonl` |
| `mtg-gate label` | built (judge needs `ANTHROPIC_API_KEY`; `--export-handcheck N` / `--audit` are free) | `data/labels/<split>.jsonl` (Opus 5.5 judge, `rubric-v1`), `handcheck_<split>.csv` (you fill `human_correct` y/n), `judge_audit_<split>.json` |
| `mtg-gate run-gates` | built: nogate / random / oracle / features / crossenc run free; `logprob` (Llama 3.1 8B on DeepInfra) and `jev` (needs `TYPESAFE_API_KEY`) are paid and must be named in `--gates` | `data/gates/<split>/<gate>.<variant>.jsonl`, `results.json`, `reports/results_<split>.md` |
| `mtg-gate review` | done (free, local only) | one-item-at-a-time page at http://127.0.0.1:8765 for the human audit; answers save into `data/labels/review_<split>.csv` |
| `mtg-gate robustness` | built (paid: Sonnet 5.5 paraphrases + Jev/logprob scoring; `--dry-run` is free) | `data/gates/<split>/robust/*.jsonl`, `paraphrases.jsonl`, `robustness.json` |
| `mtg-gate threshold` | done (free; reads cached scores) | picks answer/escalate cut-offs on dev, shows them on test → `data/gates/operating_points.json`; `--choose target:0.98` (or `budget:0.10`, …) writes the deployable `config/<gate>_gate.json` |
| `mtg-gate gate` | done (paid: the gate model on uncached records, about $0.022/question for the Opus verifier, plus a drafted answer for `--question`; `--dry-run` is free; default cap $0.50) | answer or escalate with `config/verify_gate.json` (Opus verifier, p ≥ 0.85) or `--config config/jev_gate.json`; logs the verifier's verdict and conclusion; every decision appended to `data/decisions/log.jsonl`. Escalates on no draft, gate error, or a provider model other than the pinned one; flags ~2% of answered questions for a spot check |
| `mtg-gate gate-log` | done (free) | summary of logged decisions; `--review ID --answer y/n/?` records a human verdict in `data/decisions/reviews.jsonl`; `--export-labels PATH` writes reviewed items as new eval labels |
| `mtg-gate live-fetch` | done (free; polite, cached) | recent Cranial Insertion rules Q&As with judge-written answers → `data/live/ci_questions.jsonl` (+ `ci_dropped.jsonl`); the site's text stays under the git-ignored `data/`. `live_source.build_set` fixes the article set and its tune/holdout split → `data/live/ci_set.jsonl` |
| `mtg-gate live-eval` | done (paid: Sonnet drafts + Jev + Opus and DeepSeek judges; `--dry-run` is free; default cap $0.25) | drafts, scores and labels the live split, resuming. Default `--prompt v2` writes `data/records/live.v2.jsonl`, `data/gates/live.v2/jev.post.jsonl`, `data/labels/live.v2[.<judge>].jsonl`; `--prompt v1` uses the original `live` files. `label`/`review` accept `--split live` (v1 files) |
| `mtg-gate report` | done (free; reads cached results) | `reports/report.md`, `reports/figures/*.png` |

## Data sources

All data is downloaded at build time by script and never committed.

- **Comprehensive Rules**: the official TXT from magic.wizards.com/en/rules.
  The fetcher reads the current dated link off the rules page; the effective
  date is recorded in `data/processed/meta.json` and on every rule chunk.
- **Scryfall bulk data**: `oracle_cards` and `rulings`, downloaded from the
  bulk-data API (no per-card scraping), with an identifying User-Agent as
  Scryfall requests.

## Tests

```bash
.venv/bin/pytest                 # unit tests (no network)
.venv/bin/pytest -m network      # checks against downloaded data
```

## License

This project's own code and write-ups are released under the [MIT License](LICENSE).

The license does not cover third-party material the project uses or refers to:

- **Magic: The Gathering** names, card text and Comprehensive Rules text belong to
  Wizards of the Coast (see *Disclaimer*).
- **Scryfall data** is downloaded at run time under Scryfall's terms and is not
  redistributed here.
- **Cranial Insertion** questions and answers are fetched at run time for private
  evaluation only. Their text stays in the git-ignored `data/` directory; reports refer
  to them only by id (e.g. `ci:4404:q9`).

## Disclaimer

This is unofficial Fan Content permitted under the Wizards of the Coast Fan
Content Policy. Not approved/endorsed by Wizards. Portions of the materials
used are property of Wizards of the Coast. ©Wizards of the Coast LLC.
Card data is provided by Scryfall; this project is not produced by or endorsed
by Scryfall.

**Drafting prompt.** Since 2026-12-10 the default drafting prompt is `v2` (explanation first, verdict last): on the live set it lifted draft accuracy from 66% to 79% but cut Jev's AUROC from 0.83 to 0.69 (`reports/live_v2.md`). Dev/test results were produced with `v1`; `config/jev_gate.json` was re-checked on v2 drafts and kept at 0.57.

**Deployed gate.** Since 2026-12-10 the default gate is an Opus 5.5 verifier (`config/verify_gate.json`): it re-derives the answer from the question and retrieved rules, without the gold answer, and the gate answers when its `p_correct` ≥ 0.85. The cut-off was chosen on the live v2 tune half. On the holdout half it answers about 80% of questions at 92–93% accuracy, against Jev's ~85% at the same answer rate (`reports/live_verifier.md`). It adds about $0.022 per question.
