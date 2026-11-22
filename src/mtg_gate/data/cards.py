"""Card lookup by name, built from Scryfall bulk ``oracle_cards`` + ``rulings``.

Multi-face cards ("Fire // Ice") are indexed under the full name and each face
name. Rulings are joined by ``oracle_id``.
"""

from __future__ import annotations

import gzip
import json
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

# Layouts that aren't real playable cards for rules questions.
SKIP_LAYOUTS = {"art_series", "token", "double_faced_token", "emblem", "vanguard", "scheme", "planar"}


@dataclass
class Ruling:
    published_at: str
    source: str
    comment: str


@dataclass
class Card:
    oracle_id: str
    name: str
    type_line: str
    oracle_text: str
    mana_cost: str
    keywords: list[str]
    layout: str
    rulings: list[Ruling] = field(default_factory=list)


def _iter_json(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        if ".jsonl" in path.name:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        else:
            yield from json.load(f)


def normalize(name: str) -> str:
    # Map curly quotes before the ASCII fold, which would otherwise drop them.
    s = name.replace("’", "'").replace("‘", "'")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


def _card_from_scryfall(d: dict) -> Card:
    faces = d.get("card_faces") or []
    if not d.get("oracle_text") and faces:
        oracle = "\n//\n".join(f"{f['name']}: {f.get('oracle_text', '')}" for f in faces)
        type_line = d.get("type_line") or " // ".join(f.get("type_line", "") for f in faces)
        mana = d.get("mana_cost") or " // ".join(f.get("mana_cost", "") for f in faces)
    else:
        oracle, type_line, mana = d.get("oracle_text", ""), d.get("type_line", ""), d.get("mana_cost", "")
    oid = d.get("oracle_id") or (faces[0].get("oracle_id") if faces else None)
    return Card(oid, d["name"], type_line, oracle, mana, d.get("keywords", []), d.get("layout", ""))


def build_cards(oracle_path: Path, rulings_path: Path) -> list[Card]:
    rulings: dict[str, list[Ruling]] = defaultdict(list)
    for r in _iter_json(rulings_path):
        rulings[r["oracle_id"]].append(Ruling(r["published_at"], r["source"], r["comment"]))
    cards: list[Card] = []
    for d in _iter_json(oracle_path):
        if d.get("layout") in SKIP_LAYOUTS or d.get("set_type") == "memorabilia":
            continue
        c = _card_from_scryfall(d)
        if not c.oracle_id:
            continue
        c.rulings = sorted(rulings.get(c.oracle_id, []), key=lambda r: r.published_at)
        cards.append(c)
    return cards


def write_cards(cards: list[Card], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        for c in cards:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


class CardIndex:
    def __init__(self, cards: list[Card]):
        self.cards = cards
        self._by_name: dict[str, Card] = {}
        for c in cards:
            self._by_name.setdefault(normalize(c.name), c)
            if " // " in c.name:
                for face in c.name.split(" // "):
                    self._by_name.setdefault(normalize(face), c)
        self._names = list(self._by_name)

    @classmethod
    def load(cls, path: Path) -> CardIndex:
        cards = []
        with path.open() as f:
            for line in f:
                d = json.loads(line)
                d["rulings"] = [Ruling(**r) for r in d["rulings"]]
                cards.append(Card(**d))
        return cls(cards)

    def __len__(self) -> int:
        return len(self.cards)

    def get(self, name: str) -> Card | None:
        return self._by_name.get(normalize(name))

    def fuzzy(self, name: str, limit: int = 3, min_score: float = 88.0) -> list[tuple[Card, float]]:
        hits = process.extract(normalize(name), self._names, scorer=fuzz.WRatio,
                               limit=limit, score_cutoff=min_score)
        return [(self._by_name[n], score) for n, score, _ in hits]

    def resolve(self, name: str) -> Card | None:
        """Exact match first, then the best fuzzy match above threshold."""
        exact = self.get(name)
        if exact:
            return exact
        hits = self.fuzzy(name, limit=1)
        return hits[0][0] if hits else None
