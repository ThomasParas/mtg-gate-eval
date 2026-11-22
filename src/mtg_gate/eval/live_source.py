"""Live-question source: Cranial Insertion, a judge-run rules Q&A column (archive online).

Each article holds ~20 real player questions, each answered by a judge. We use the
judge's answer as the gold answer. Nothing is held out of the pipeline's evidence: this
set measures the gate under live conditions, where the draft has the evidence and can
still misread it.

The text belongs to the site. Raw pages and parsed Q&As live under ``data/live/`` (git
ignores ``data/``) and are used only for this private evaluation. Fetching is polite: a
fixed delay between requests, a cached copy of every page, never re-fetched.
"""

from __future__ import annotations

import html as H
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from mtg_gate.data import DATA_DIR

BASE = "https://www.cranialinsertion.com/article/{}"
LIVE_DIR = DATA_DIR / "live"
RAW_DIR = LIVE_DIR / "raw"
QA_PATH = LIVE_DIR / "ci_questions.jsonl"
DROPPED_PATH = LIVE_DIR / "ci_dropped.jsonl"
DELAY_S = 2.0

# Questions about tournament policy, formats or deck building rather than game rules.
OFF_TOPIC = re.compile(
    r"\b(tournament|judge call|penalt(y|ies)|game loss|warning|infraction|sideboard|"
    r"banned|ban list|legal in (standard|modern|pioneer|legacy|vintage|commander|pauper)|"
    r"deck ?(building|list)|decklist|proxy|proxies|sleeve|mulligan|companion|"
    r"color identity|singleton|format|bleed(ing)?|in (japanese|chinese|korean|german|french)|"
    r"foreign[- ]language)\b", re.I)
MIN_QUESTION_CHARS = 40

# Articles that are not rules Q&A (e.g. the farewell FAQ about the site itself).
EXCLUDE_ARTICLES = {4422: "farewell FAQ about the site, not rules questions"}


@dataclass
class QA:
    id: str
    article: int
    published: str              # ISO date
    title: str
    question: str
    cards: list[str]            # cards linked in the question (what a player would name)
    answer: str                 # the judge's answer: the gold answer
    answer_cards: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ fetch

def fetch(article: int, client=None, raw_dir: Path = RAW_DIR, delay: float = DELAY_S) -> str | None:
    """Cached page text, or None for a missing article. Sleeps only on a real request."""
    path = raw_dir / f"{article}.html"
    if path.exists():
        return path.read_text(errors="ignore") or None
    import httpx
    ua = os.environ.get("MTG_GATE_USER_AGENT", "mtg-gate-eval/0.1")
    client = client or httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": ua})
    r = client.get(BASE.format(article))
    time.sleep(delay)
    raw_dir.mkdir(parents=True, exist_ok=True)
    text = r.text if r.status_code == 200 and "articleTitle" in r.text else ""
    path.write_text(text)                       # cache misses too, so we never re-ask
    return text or None


# ------------------------------------------------------------------ parse

_DATE = re.compile(r"Published on (\d{2})/(\d{2})/(\d{4})")
_TITLE = re.compile(r'<h1 class="articleTitle">(.*?)</h1>', re.S)
_CARD = re.compile(r'<a [^>]*class="autocard"[^>]*>(.*?)</a>', re.S)
_BLOCK_SPLIT = re.compile(r'<hr style="background-color:dodgerblue[^>]*>')
_TRANS = re.compile(r'<p class="cranialTranslation">(.*?)</p>', re.S)


def _text(fragment: str) -> str:
    t = re.sub(r"<br\s*/?>", "\n", fragment)
    t = H.unescape(re.sub(r"<[^>]+>", "", t))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()


def _cards(fragment: str) -> list[str]:
    out = []
    for c in _CARD.findall(fragment):
        c = H.unescape(re.sub(r"<[^>]+>", "", c)).strip()
        if c and c not in out:
            out.append(c)
    return out


def is_english(page: str, article: int) -> bool:
    """Translations are separate articles; the translation box names the English id."""
    m = _TRANS.search(page)
    if m:
        eng = re.search(r'article/(\d+)"[^>]*>\s*English', m.group(1))
        if eng:
            return int(eng.group(1)) == article
    words = re.findall(r"[a-z]+", _text(page).lower())
    return sum(w in ("the", "you", "and", "that") for w in words) > 0.03 * max(len(words), 1)


def parse(page: str, article: int) -> tuple[dict, list[QA], list[dict]]:
    """(article meta, kept Q&As, dropped blocks with a reason)."""
    d = _DATE.search(page)
    pub = date(int(d.group(3)), int(d.group(1)), int(d.group(2))).isoformat() if d else ""
    t = _TITLE.search(page)
    meta = {"article": article, "published": pub, "title": _text(t.group(1)) if t else ""}
    kept, dropped = [], []
    for block in _BLOCK_SPLIT.split(page):
        m = re.search(r'<span id="(q\d+)" class="artanchor"[^>]*><b>Q:</b></span>', block)
        if not m:
            continue
        qid = f"ci:{article}:{m.group(1)}"
        body = block[m.end():]
        body = re.split(r'<div class="(?:sidebar|footer|comments)', body)[0]
        parts = re.split(r"<b>\s*([QA]):\s*</b>", body)
        # parts: [question, 'A', answer, ('Q', followup, 'A', ...)]
        if len(parts) < 3 or parts[1] != "A":
            dropped.append({"id": qid, "reason": "no answer"})
            continue
        if len(parts) > 3:
            dropped.append({"id": qid, "reason": "follow-up exchange (multi-turn)"})
            continue
        q_html, a_html = parts[0], parts[2]
        q, a = _text(q_html), _text(a_html)
        reason = None
        if "<img" in q_html:
            reason = "question needs an image"
        elif OFF_TOPIC.search(q):
            reason = "tournament policy / format / deck building"
        elif len(q) < MIN_QUESTION_CHARS or len(a) < 15:
            reason = "too short"
        if reason:
            dropped.append({"id": qid, "reason": reason})
            continue
        kept.append(QA(qid, article, pub, meta["title"], q, _cards(q_html), a, _cards(a_html)))
    vocab = _cards(page)             # every card linked anywhere in the article (intro too)
    for x in kept:                   # "Deadpool" in text, "Deadpool, Trading Card" linked earlier
        for c in vocab:
            short = c.split(",")[0].split(" // ")[0]
            if c not in x.cards and len(short) >= 4 and re.search(
                    rf"\b{re.escape(short)}\b", x.question):
                x.cards.append(c)
    return meta, kept, dropped


# ------------------------------------------------------------------ collect

def collect(start: int, since: str, want: int, max_articles: int = 80, client=None,
            raw_dir: Path = RAW_DIR, delay: float = DELAY_S, log=print) -> dict:
    """Walk back from `start` over English articles published on/after `since` until
    `want` questions are kept (whole articles only, so the by-article split stays clean)."""
    kept, dropped, articles = [], [], []
    a = start
    for _ in range(max_articles):
        if len(kept) >= want or a <= 0:
            break
        page = fetch(a, client, raw_dir, delay)
        a -= 1
        if not page or not is_english(page, a + 1) or (a + 1) in EXCLUDE_ARTICLES:
            continue
        meta, k, d = parse(page, a + 1)
        if meta["published"] and meta["published"] < since:
            log(f"  article {a + 1} is from {meta['published']}, before {since}: stop")
            break
        if not k and not d:
            continue                            # not a Q&A article
        articles.append({**meta, "kept": len(k), "dropped": len(d)})
        kept += k
        dropped += [{**x, "article": a + 1} for x in d]
        log(f"  article {a + 1} ({meta['published']}) {meta['title'][:40]!r}: "
            f"kept {len(k)}, dropped {len(d)}  [total {len(kept)}]")
    return {"articles": articles, "kept": kept, "dropped": dropped}


def write(res: dict, qa_path: Path = QA_PATH, dropped_path: Path = DROPPED_PATH) -> None:
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    qa_path.write_text("".join(json.dumps(asdict(q), ensure_ascii=False) + "\n" for q in res["kept"]))
    dropped_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res["dropped"]))


def load(path: Path = QA_PATH) -> list[QA]:
    return [QA(**json.loads(l)) for l in path.open() if l.strip()]


SET_PATH = LIVE_DIR / "ci_set.jsonl"


def build_set(qs: list[QA], n_articles: int, resolve, seed: int = 0) -> list[dict]:
    """The newest `n_articles` articles' questions, in `mtg-gate gate --questions` format,
    each assigned to split `tune` or `holdout` **by article** (seeded, ~half the questions
    each), fixed before any results are seen. `resolve(name)` drops card links that aren't
    real cards (the site also links rules terms)."""
    import random
    arts = sorted({q.article for q in qs}, reverse=True)[:n_articles]
    sizes = {a: sum(q.article == a for q in qs) for a in arts}
    order = arts[:]
    random.Random(seed).shuffle(order)
    tune, n = set(), 0
    total = sum(sizes.values())
    for a in order:                                   # greedy fill to ~half by questions
        if n + sizes[a] / 2 <= total / 2:
            tune.add(a)
            n += sizes[a]
    out = []
    for q in qs:
        if q.article not in sizes:
            continue
        out.append({"id": q.id, "question": q.question,
                    "cards": [c for c in q.cards if resolve(c)],
                    "reference": q.answer, "reference_note": "judge-written (Cranial Insertion)",
                    "topic": f"ci:{q.article}", "article": q.article, "published": q.published,
                    "split": "tune" if q.article in tune else "holdout"})
    return out
