"""Data layer: fetch, cache, and parse the Comprehensive Rules and Scryfall bulk data."""

from __future__ import annotations

import json
from pathlib import Path

from .cards import CardIndex, build_cards, write_cards
from .fetch import DATA_DIR, fetch_all, load_manifest
from .rules import RuleChunk, load_chunks, parse_rules, write_chunks

PROCESSED = DATA_DIR / "processed"
RULES_PATH = PROCESSED / "rules.jsonl"
CARDS_PATH = PROCESSED / "cards.jsonl"
META_PATH = PROCESSED / "meta.json"


def build_processed() -> dict:
    """Parse raw downloads into processed/ files and return a summary."""
    m = load_manifest()
    chunks = parse_rules(Path(m["comprehensive_rules"].path))
    write_chunks(chunks, RULES_PATH)
    cards = build_cards(Path(m["scryfall_oracle_cards"].path), Path(m["scryfall_rulings"].path))
    write_cards(cards, CARDS_PATH)
    meta = {
        "cr_effective_date": chunks[0].effective_date,
        "cr_version_stamp": m["comprehensive_rules"].version,
        "scryfall_oracle_updated_at": m["scryfall_oracle_cards"].version,
        "scryfall_rulings_updated_at": m["scryfall_rulings"].version,
        "n_rule_chunks": len(chunks),
        "n_rule_chunks_by_kind": {k: sum(c.kind == k for c in chunks)
                                  for k in ("section", "rule", "subrule", "glossary")},
        "n_cards": len(cards),
        "n_cards_with_rulings": sum(bool(c.rulings) for c in cards),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


__all__ = ["CardIndex", "RuleChunk", "build_processed", "fetch_all", "load_chunks",
           "RULES_PATH", "CARDS_PATH", "META_PATH"]
