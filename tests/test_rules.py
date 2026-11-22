from pathlib import Path

import pytest

from mtg_gate.data.fetch import find_cr_txt_url
from mtg_gate.data.rules import parse_rules, referenced_rule_ids

FIXTURE = """﻿Magic: The Gathering Comprehensive Rules\r
\r
These rules are effective as of November 6, 2026.\r
\r
Contents\r
\r
1. Game Concepts\r
100. General\r
Glossary\r
Credits\r
\r
1. Game Concepts\r
\r
100. General\r
\r
100.1. These Magic rules apply to any Magic game.\r
\r
100.1a A two-player game is a game that begins with only two players.\r
Example: A continuation example.\r
\r
119.1d. In a two-player Brawl game, each player's starting life total is 25.\r
\r
606.5 If the total cost to activate a loyalty ability contains multiple costs, they're combined.\r
\r
7. Additional Rules\r
\r
702. Keyword Abilities\r
\r
702.19. Trample\r
\r
702.19b The controller of an attacking creature with trample first assigns damage. (See rule 510.)\r
Example: A 6/6 green creature with trample is blocked.\r
Example: Another example.\r
\r
Glossary\r
\r
Trample\r
A keyword ability that modifies how a creature assigns combat damage. See rule 702.19.\r
\r
Credits\r
\r
Thanks.\r
"""


@pytest.fixture
def chunks(tmp_path: Path):
    p = tmp_path / "cr.txt"
    p.write_bytes(FIXTURE.encode("utf-8"))
    return {c.rule_id: c for c in parse_rules(p)}


def test_effective_date_on_every_chunk(chunks):
    assert {c.effective_date for c in chunks.values()} == {"2026-11-06"}


def test_rule_kinds_and_parents(chunks):
    assert chunks["100"].kind == "section"
    assert chunks["100.1"].kind == "rule" and chunks["100.1"].parent == "100"
    assert chunks["702.19b"].kind == "subrule" and chunks["702.19b"].parent == "702.19"


def test_examples_attach_to_preceding_rule(chunks):
    assert len(chunks["702.19b"].examples) == 2
    assert "Example: A 6/6" in chunks["702.19b"].full_text


def test_inconsistent_trailing_periods_still_split(chunks):
    # Real quirks in the official text: missing and extra trailing periods.
    assert chunks["606.5"].text.startswith("If the total cost")
    assert chunks["119.1d"].text.startswith("In a two-player Brawl")
    assert "loyalty" not in chunks["100.1a"].text


def test_toc_is_skipped_and_glossary_parsed(chunks):
    assert "glossary:Trample" in chunks
    assert chunks["glossary:Trample"].text.startswith("A keyword ability")
    assert not any(k.startswith("glossary:Credits") for k in chunks)


def test_referenced_rule_ids(chunks):
    assert referenced_rule_ids(chunks["glossary:Trample"].text, chunks) == ["702.19"]
    assert referenced_rule_ids("see rule 999.9", chunks) == []


def test_find_cr_txt_url_picks_newest_and_encodes_space():
    html = ('<a href="https://media.wizards.com/2026/downloads/MagicCompRules 20260601.txt">'
            '<a href="https://media.wizards.com/2026/downloads/MagicCompRules 20261106.txt">'
            '<a href="https://media.wizards.com/2026/downloads/MagicCompRules 20261106.pdf">')
    url, stamp = find_cr_txt_url(html)
    assert stamp == "20261106"
    assert url == "https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt"
