"""Hybrid rules retrieval: BM25 + dense embeddings, fused with reciprocal rank fusion.

Also pulls in rules implied by resolved cards: keyword rules (702.x / 701.x whose
title matches a card keyword) and rule numbers referenced in oracle text or rulings.

Only the embeddings (``.npy``) and id list (JSON) are persisted; BM25 over ~4k
chunks rebuilds in well under a second, so it isn't serialized.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from mtg_gate.data import DATA_DIR, RULES_PATH, load_chunks
from mtg_gate.data.cards import Card
from mtg_gate.data.rules import RuleChunk, referenced_rule_ids

INDEX_DIR = DATA_DIR / "index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _chunk_text(c: RuleChunk) -> str:
    return f"{c.rule_id} {c.full_text}"


@dataclass
class Hit:
    rule_id: str
    score: float
    via: str  # "hybrid" | "keyword" | "reference"


def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def build_index(dest: Path = INDEX_DIR) -> dict:
    chunks = list(load_chunks(RULES_PATH).values())
    ids = [c.rule_id for c in chunks]
    emb = _embedder().encode([_chunk_text(c) for c in chunks], batch_size=64,
                             normalize_embeddings=True, show_progress_bar=True)
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "embeddings.npy", emb.astype(np.float32))
    meta = {"rule_ids": ids, "embed_model": EMBED_MODEL, "n": len(ids)}
    (dest / "meta.json").write_text(json.dumps(meta))
    return {"n": len(ids), "embed_model": EMBED_MODEL, "dim": int(emb.shape[1])}


class Retriever:
    def __init__(self, index_dir: Path = INDEX_DIR):
        meta = json.loads((index_dir / "meta.json").read_text())
        self.ids: list[str] = meta["rule_ids"]
        self.rules: dict[str, RuleChunk] = load_chunks(RULES_PATH)
        if [r for r in self.rules] != self.ids:
            raise RuntimeError("Index is stale relative to rules.jsonl; rerun `mtg-gate build-index`")
        self.bm25 = BM25Okapi([tokenize(_chunk_text(self.rules[r])) for r in self.ids])
        self.emb = np.load(index_dir / "embeddings.npy")
        self.model = _embedder()
        # keyword name -> rule id, from titles like "702.19. Trample" / "701.3. Attach"
        self.keyword_rule = {self.rules[r].text.lower(): r for r in self.ids
                             if re.fullmatch(r"70[12]\.\d+", r)}

    def search(self, query: str, k: int = 8, pool: int = 50) -> list[Hit]:
        bm = self.bm25.get_scores(tokenize(query))
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        dense = self.emb @ q
        fused: dict[int, float] = {}
        for ranking in (np.argsort(-bm)[:pool], np.argsort(-dense)[:pool]):
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)
        top = sorted(fused.items(), key=lambda t: -t[1])[:k]
        return [Hit(self.ids[i], s, "hybrid") for i, s in top]

    def card_rules(self, cards: list[Card], per_keyword: int = 3) -> list[Hit]:
        hits: list[Hit] = []
        for c in cards:
            for kw in c.keywords:
                base = self.keyword_rule.get(kw.lower())
                if base:
                    subs = [r for r in self.ids if r.startswith(base) and r != base
                            and r[len(base):len(base) + 1].isalpha()][:per_keyword]
                    hits += [Hit(r, 0.0, "keyword") for r in subs]
            text = c.oracle_text + " " + " ".join(r.comment for r in c.rulings)
            hits += [Hit(r, 0.0, "reference") for r in referenced_rule_ids(text, self.rules)]
        return hits

    def retrieve(self, query: str, cards: list[Card], k: int = 8) -> list[Hit]:
        out, seen = [], set()
        for h in self.search(query, k=k) + self.card_rules(cards):
            if h.rule_id not in seen:
                seen.add(h.rule_id)
                out.append(h)
        return out
