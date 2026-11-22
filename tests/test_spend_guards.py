"""Spend guardrails, exercised with a fake Anthropic client (no network, no cost)."""

from types import SimpleNamespace

import pytest

from mtg_gate import llm
from mtg_gate.llm import Budget, BudgetExceeded, UnknownPrice, cost_usd, ledger_total


class FakeClient:
    """Returns a fixed-usage response; counts calls so tests can assert none slipped through."""

    def __init__(self, in_tok=10_000, out_tok=2_000, stop="end_turn"):
        self.calls = 0
        self.in_tok, self.out_tok, self.stop = in_tok, out_tok, stop
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        return SimpleNamespace(
            model=kw["model"], _request_id=f"req_{self.calls}", stop_reason=self.stop,
            stop_details=None, usage=SimpleNamespace(input_tokens=self.in_tok, output_tokens=self.out_tok),
            content=[SimpleNamespace(type="text", text='{"ok": true}')])


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "LEDGER_PATH", tmp_path / "ledger.jsonl")
    monkeypatch.setenv("MTG_GATE_PROJECT_BUDGET_USD", "1000")
    client = FakeClient()
    monkeypatch.setattr(llm, "_client", client)
    return client, tmp_path / "ledger.jsonl"


def call(budget, i, model="claude-opus-5-5"):
    return llm.structured_call(system="s", user=f"u{i}", schema={"type": "object"},
                               budget=budget, model=model)


def test_unknown_model_price_refuses_before_any_call(fake):
    client, ledger = fake
    with pytest.raises(UnknownPrice):
        call(Budget(max_usd=10, ledger_path=ledger), 0, model="claude-mystery-9")
    assert client.calls == 0
    with pytest.raises(UnknownPrice):
        cost_usd("gpt-whatever", 1, 1)


def test_per_run_cap_blocks_the_call_that_would_exceed_it(fake):
    client, ledger = fake
    b = Budget(max_usd=0.15, ledger_path=ledger)  # each fake call costs $0.08 on Opus
    call(b, 0)
    with pytest.raises(BudgetExceeded):
        for i in range(1, 5):
            call(b, i)
    assert b.spent_usd <= 0.15 + 1e-9


def test_project_cap_spans_separate_runs(fake, monkeypatch):
    client, ledger = fake
    monkeypatch.setenv("MTG_GATE_PROJECT_BUDGET_USD", "0.20")
    call(Budget(max_usd=10, ledger_path=ledger), 0)      # run 1
    call(Budget(max_usd=10, ledger_path=ledger), 1)      # run 2: ledger now ~$0.16
    with pytest.raises(BudgetExceeded, match="project cap"):
        call(Budget(max_usd=10, ledger_path=ledger), 2)  # run 3 refused despite fresh per-run budget
    assert client.calls == 2


def test_pilot_projection_stops_run_early(fake):
    client, ledger = fake
    b = Budget(max_usd=2.0, ledger_path=ledger)
    n_items = 100  # 100 × $0.08 = $8 projected, over the $2 cap
    with pytest.raises(BudgetExceeded, match="Pilot projection"):
        for i in range(n_items):
            out = call(b, i)
            b.item_done(paid=not out["cached"], remaining=n_items - i - 1)
    assert client.calls == llm.PILOT_ITEMS  # stopped right after the pilot, not at the cap


def test_cache_hits_are_free_and_not_counted_as_paid(fake):
    client, ledger = fake
    b = Budget(max_usd=10, ledger_path=ledger)
    assert call(b, 0)["cached"] is False
    assert call(b, 0)["cached"] is True
    assert client.calls == 1 and b.cache_hits == 1


def test_billed_refusals_are_still_recorded(fake, monkeypatch):
    client, ledger = fake
    client.stop = "refusal"
    with pytest.raises(llm.Refused) as e:
        call(Budget(max_usd=10, ledger_path=ledger), 0)
    assert ledger_total(ledger) > 0 and e.value.cached is False
    # The refusal is cached: a rerun raises again without another paid call.
    with pytest.raises(llm.Refused) as e2:
        call(Budget(max_usd=10, ledger_path=ledger), 0)
    assert e2.value.cached is True and client.calls == 1


def test_limit_pilot_samples_every_source_and_extends_cache():
    from mtg_gate.cli import balanced_head
    cands = [SimpleNamespace(kind="cr_example", i=i) for i in range(4)] + \
            [SimpleNamespace(kind="ruling", i=i) for i in range(6)]
    five, ten = balanced_head(cands, 5), balanced_head(cands, 10)
    assert {c.kind for c in five} == {"cr_example", "ruling"}
    assert all(c in ten for c in five)          # bigger pilot reuses the smaller one's cache
    assert len(ten) == 10 and len(balanced_head(cands, 99)) == 10


def test_upfront_estimate_uses_measured_cost_once_piloted(tmp_path):
    import json
    from mtg_gate.cli import MIN_MEASURED_CALLS, SAFETY_MARGIN, measured_per_call
    ledger = tmp_path / "ledger.jsonl"
    rows = [{"stage": "build-eval", "model": "m", "cost_usd": 0.004}] * (MIN_MEASURED_CALLS - 1)
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert measured_per_call("m", "build-eval", ledger)[0] is None      # too few: fall back
    with ledger.open("a") as f:
        f.write(json.dumps(rows[0]) + "\n")
    per, _ = measured_per_call("m", "build-eval", ledger)
    assert abs(per - 0.004 * SAFETY_MARGIN) < 1e-12
    assert measured_per_call("other-model", "build-eval", ledger)[0] is None


def test_max_tokens_is_billed_cached_and_skippable(fake):
    client, ledger = fake
    client.stop = "max_tokens"
    with pytest.raises(llm.Truncated) as e:
        call(Budget(max_usd=10, ledger_path=ledger), 0)
    assert e.value.cached is False and ledger_total(ledger) > 0
    with pytest.raises(llm.Skipped) as e2:   # rerun: no new paid call
        call(Budget(max_usd=10, ledger_path=ledger), 0)
    assert e2.value.cached is True and client.calls == 1
