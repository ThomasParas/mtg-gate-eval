"""Checks against the real downloaded data. Run `mtg-gate fetch-data` first.

Milestone 1 acceptance: a known keyword rule round-trips by id, chunk counts
match an independent count of the raw text, and card lookup + rulings join work.
"""

import json
import re
from pathlib import Path

import pytest

from mtg_gate.data import CARDS_PATH, META_PATH, RULES_PATH, CardIndex, load_chunks
from mtg_gate.data.fetch import load_manifest

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(not RULES_PATH.exists(), reason="run `mtg-gate fetch-data` first"),
]


@pytest.fixture(scope="module")
def rules():
    return load_chunks(RULES_PATH)


@pytest.fixture(scope="module")
def cards():
    return CardIndex.load(CARDS_PATH)


def test_keyword_rule_round_trips_by_id(rules):
    c = rules["702.19b"]
    assert "trample" in c.text.lower()
    assert c.parent == "702.19" and rules["702.19"].text == "Trample"
    assert c.examples, "trample rule should carry its examples"


def test_counts_match_independent_raw_count(rules):
    raw = Path(load_manifest()["comprehensive_rules"].path).read_bytes().decode("utf-8-sig")
    lines = raw.replace("\r\n", "\n").split("\n")
    start = max(i for i, l in enumerate(lines) if l.strip() == "1. Game Concepts")
    end = max(i for i, l in enumerate(lines) if l.strip() == "Glossary")
    body = lines[start:end]
    expected = sum(bool(re.match(r"^\d{3}(\.\d+)?[a-z]?\.?\s", l)) for l in body)
    parsed = sum(c.kind != "glossary" for c in rules.values())
    assert parsed == expected
    assert parsed > 3000  # sanity: the CR has thousands of rules


def test_effective_date_recorded(rules):
    meta = json.loads(META_PATH.read_text())
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta["cr_effective_date"])
    assert {c.effective_date for c in rules.values()} == {meta["cr_effective_date"]}


def test_card_lookup_and_rulings_join(cards):
    bolt = cards.get("Lightning Bolt")
    assert bolt and "3 damage" in bolt.oracle_text
    fire_ice = cards.get("Ice")
    assert fire_ice and fire_ice.name == "Fire // Ice"
    assert cards.resolve("Lightening Bolt").name == "Lightning Bolt"
    assert sum(bool(c.rulings) for c in cards.cards) > 10_000
