from mtg_gate.data.cards import Card, CardIndex, Ruling, normalize


def _idx() -> CardIndex:
    return CardIndex([
        Card("o1", "Fire // Ice", "Instant // Instant", "Fire: ...\n//\nIce: ...", "", [], "split"),
        Card("o2", "Lightning Bolt", "Instant", "Lightning Bolt deals 3 damage to any target.",
             "{R}", [], "normal", [Ruling("2024-01-01", "wotc", "It can target a battle.")]),
        Card("o3", "Jötun Grunt", "Creature — Giant Soldier", "Cumulative upkeep", "{1}{W}",
             ["Cumulative upkeep"], "normal"),
    ])


def test_normalize_handles_case_accents_and_quotes():
    assert normalize("  JÖTUN   Grunt ") == "jotun grunt"
    assert normalize("Urza’s Tower") == "urza's tower"


def test_exact_and_face_lookup():
    idx = _idx()
    assert idx.get("lightning bolt").oracle_id == "o2"
    assert idx.get("Ice").oracle_id == "o1"
    assert idx.get("Fire // Ice").oracle_id == "o1"


def test_fuzzy_resolution_and_cutoff():
    idx = _idx()
    assert idx.resolve("Lightening Bolt").oracle_id == "o2"
    assert idx.resolve("Jotun Grunt").oracle_id == "o3"
    assert idx.resolve("Completely Unrelated Name") is None
