"""Find card names mentioned in a question (exact + fuzzy) against Scryfall names."""

from __future__ import annotations

import re

from rapidfuzz import fuzz, process

from mtg_gate.data.cards import Card, CardIndex, normalize

_TOKEN = re.compile(r"[A-Za-zÀ-ÿ0-9'’,\-]+")
MAX_NGRAM = 7


def _spans(question: str) -> list[tuple[int, int, str]]:
    toks = [(m.start(), m.end()) for m in _TOKEN.finditer(question)]
    out = []
    for i in range(len(toks)):
        for j in range(min(len(toks), i + MAX_NGRAM), i, -1):
            s, e = toks[i][0], toks[j - 1][1]
            out.append((s, e, question[s:e].strip(",")))
    return out


def resolve_cards(question: str, index: CardIndex, fuzzy_min: float = 92.0) -> list[tuple[Card, str, float]]:
    """Return ``(card, matched_text, score)``; longest non-overlapping matches win.

    Single-word names must be capitalized in the question, so common words like
    "fog" or "shock" in ordinary prose don't resolve to cards.
    """
    found: list[tuple[int, int, Card, str, float]] = []
    taken: set[int] = set()
    # Longest spans first so "Fire // Ice" / "Teferi, Hero of Dominaria" beat their parts.
    for s, e, text in sorted(_spans(question), key=lambda t: -(t[1] - t[0])):
        if taken & set(range(s, e)):
            continue
        words = text.split()
        if len(words) == 1 and not text[:1].isupper():
            continue
        card = index.get(text)
        score = 100.0
        if card is None and len(words) >= 2 and text[:1].isupper():
            hit = process.extractOne(normalize(text), index._names, scorer=fuzz.ratio,
                                     score_cutoff=fuzzy_min)
            if hit:
                card, score = index._by_name[hit[0]], hit[1]
        if card is None:
            continue
        found.append((s, e, card, text, score))
        taken |= set(range(s, e))
    found.sort()
    seen, out = set(), []
    for _, _, card, text, score in found:
        if card.oracle_id not in seen:
            seen.add(card.oracle_id)
            out.append((card, text, score))
    return out
