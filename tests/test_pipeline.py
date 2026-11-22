import pytest

from mtg_gate.data import RULES_PATH
from mtg_gate.data.cards import Card, CardIndex, Ruling
from mtg_gate.eval.dataset import EvalItem, split_for
from mtg_gate.pipeline.resolve import resolve_cards


def _idx() -> CardIndex:
    return CardIndex([
        Card("o1", "Fog", "Instant", "Prevent all combat damage.", "{G}", [], "normal"),
        Card("o2", "Teferi, Hero of Dominaria", "Legendary Planeswalker — Teferi", "...", "", [], "normal"),
        Card("o3", "Lightning Bolt", "Instant", "3 damage", "{R}", [], "normal"),
        Card("o4", "Fire // Ice", "Instant // Instant", "...", "", [], "split"),
    ])


def test_resolve_longest_match_and_possessive():
    hits = resolve_cards("Can I Lightning Bolt in response to Teferi, Hero of Dominaria's -3?", _idx())
    assert [c.name for c, _, _ in hits] == ["Lightning Bolt", "Teferi, Hero of Dominaria"]


def test_resolve_ignores_lowercase_common_words():
    assert resolve_cards("Can I fog the damage?", _idx()) == []
    assert [c.name for c, _, _ in resolve_cards("I cast Fog.", _idx())] == ["Fog"]


def test_resolve_split_card_face():
    assert [c.name for c, _, _ in resolve_cards("Does Ice draw a card?", _idx())] == ["Fire // Ice"]


def test_split_is_deterministic_and_roughly_balanced():
    ids = [f"item{i}" for i in range(2000)]
    assert [split_for(i) for i in ids] == [split_for(i) for i in ids]
    dev = sum(split_for(i) == "dev" for i in ids) / len(ids)
    assert 0.36 < dev < 0.44


@pytest.mark.network
@pytest.mark.skipif(not RULES_PATH.exists(), reason="run `mtg-gate fetch-data` first")
def test_held_out_passages_never_reach_evidence():
    from mtg_gate.pipeline.run import Pipeline
    pipe = Pipeline()
    bolt = pipe.cards.get("Tarmogoyf")
    bolt_ruling = bolt.rulings[-1].comment
    trample_ex = pipe.retriever.rules["702.19b"].examples[0]

    def item(kind, passage, q):
        return EvalItem(id="t", question=q, cards=["Tarmogoyf"], gold_answer="", answer_type="short",
                        gold_rules=[], topic="other", difficulty=1, source=kind, split="dev",
                        source_ref={"kind": kind, "passage": passage, "rule_id": None, "oracle_id": None},
                        generator_meta={})

    rec = pipe.evidence(item("ruling", bolt_ruling, "How big is Tarmogoyf if a land and an instant are in graveyards?"))
    assert bolt_ruling not in rec.evidence_text(max_rulings=100)

    rec = pipe.evidence(item("cr_example", trample_ex,
                             "A trampler is blocked by a creature with protection; how is damage assigned?"))
    assert any(r.rule_id == "702.19b" for r in rec.rules), "source rule itself should still be retrievable"
    assert trample_ex not in rec.evidence_text()
