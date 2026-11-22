"""Cranial Insertion parser and collector — offline (fake pages, no network)."""

import pytest

from mtg_gate.eval import live_source as L

HR = '<hr style="background-color:dodgerblue; height:3px; border:1px inset;" /><br />'


def card(n):
    return f'<a href="x?name={n}" class="autocard" onClick="z">{n}</a>'


def page(art, date="07/07/2025", blocks=(), eng=None):
    trans = (f'<p class="cranialTranslation"><a href="article/{art + 1}">Deutsch</a>'
             f'<a href="article/{eng}">English</a></p>') if eng else ""
    body = HR.join([f"intro, mail us"] + [
        f'<span id="q{i}" class="artanchor" title="q{i}"><b>Q:</b></span> {q}<br /><br /><b>A:</b> {a}<br />'
        for i, (q, a) in enumerate(blocks, 1)])
    return (f'<p><i>Published on {date}</i></p><h1 class="articleTitle">Title {art}</h1>{trans}'
            f"<div>{body}</div>")


GOOD = (f"If I cast {card('Shock')} on {card('Grizzly Bears')}, what happens to the bears?",
        f"It dies; {card('Shock')} deals 2 damage, which is lethal.")


def test_parse_pairs_cards_and_drop_reasons():
    p = page(10, blocks=[
        GOOD,
        ("Is this card banned in Modern, or legal in standard for my tournament?", "Ask the rules."),
        (f"Look at this board state <img src='x.png'> what happens with {card('Shock')}?", "It works fine here."),
        ("Can I respond to a triggered ability with an instant?<b>A:</b> Yes.<b>Q:</b> And then?",
         "Then it resolves normally."),
    ])
    meta, kept, dropped = L.parse(p, 10)
    assert meta == {"article": 10, "published": "2025-07-07", "title": "Title 10"}
    assert len(kept) == 1
    q = kept[0]
    assert q.id == "ci:10:q1" and q.cards == ["Shock", "Grizzly Bears"] and q.answer_cards == ["Shock"]
    assert q.question.startswith("If I cast Shock") and q.answer.startswith("It dies")
    assert [d["reason"] for d in dropped] == ["tournament policy / format / deck building",
                                              "question needs an image",
                                              "follow-up exchange (multi-turn)"]


def test_is_english_uses_translation_box():
    assert L.is_english(page(10, eng=10, blocks=[GOOD]), 10)
    assert not L.is_english(page(11, eng=10, blocks=[GOOD]), 11)


def test_collect_walks_back_caches_and_stops_at_date(tmp_path):
    pages = {5: page(5, blocks=[GOOD] * 3), 4: "", 3: page(3, blocks=[GOOD] * 2),
             2: page(2, date="12/30/2023", blocks=[GOOD])}

    class Client:
        calls = []

        def get(self, url):
            n = int(url.rsplit("/", 1)[1])
            self.calls.append(n)

            class R:
                status_code = 200 if pages.get(n) else 404
                text = pages.get(n, "")
            return R()

    c = Client()
    res = L.collect(5, since="2024-01-01", want=100, client=c, raw_dir=tmp_path, delay=0,
                    log=lambda *_: None)
    assert [a["article"] for a in res["articles"]] == [5, 3]           # 4 missing, 2 too old
    assert len(res["kept"]) == 5 and c.calls == [5, 4, 3, 2]
    L.collect(5, since="2024-01-01", want=100, client=c, raw_dir=tmp_path, delay=0,
              log=lambda *_: None)
    assert c.calls == [5, 4, 3, 2]                                     # second run: all cached
    small = L.collect(5, since="2024-01-01", want=2, client=c, raw_dir=tmp_path, delay=0,
                      log=lambda *_: None)
    assert len(small["kept"]) == 3                                     # whole articles only


def test_write_and_load_roundtrip(tmp_path):
    _, kept, _ = L.parse(page(9, blocks=[GOOD]), 9)
    L.write({"kept": kept, "dropped": []}, tmp_path / "q.jsonl", tmp_path / "d.jsonl")
    assert L.load(tmp_path / "q.jsonl") == kept


def test_build_set_splits_by_article_and_filters_cards():
    qs = []
    for art in range(10, 20):
        _, k, _ = L.parse(page(art, blocks=[GOOD] * (2 + art % 3)), art)
        qs += k
    s = L.build_set(qs, n_articles=8, resolve=lambda c: c != "Grizzly Bears", seed=0)
    assert {r["article"] for r in s} == set(range(12, 20))           # newest 8 articles
    by_art = {}
    for r in s:
        by_art.setdefault(r["article"], set()).add(r["split"])
        assert r["cards"] == ["Shock"] and r["reference"].startswith("It dies")
    assert all(len(v) == 1 for v in by_art.values())                 # no article in both
    n_tune = sum(r["split"] == "tune" for r in s)
    assert 0.35 < n_tune / len(s) < 0.65
    assert s == L.build_set(qs, n_articles=8, resolve=lambda c: c != "Grizzly Bears", seed=0)


def test_plain_text_card_mention_uses_article_vocabulary():
    p = page(20, blocks=[
        (f"What does {card('Deadpool, Trading Card')} do when it enters the battlefield?", "It exchanges text boxes."),
        ("Can I respond to Deadpool's ability by removing the other creature?", "Yes, then it does nothing."),
        ("Judge, my opponent is bleeding on the table. What should we do here?", "Call a judge."),
        ("Something something something layers", "Layers."),
    ])
    _, kept, dropped = L.parse(p, 20)
    assert [k.cards for k in kept] == [["Deadpool, Trading Card"], ["Deadpool, Trading Card"]]
    assert [d["reason"] for d in dropped] == ["tournament policy / format / deck building", "too short"]
