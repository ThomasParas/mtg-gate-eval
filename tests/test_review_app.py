"""Local review app: answers save into the review CSV; the judge's verdict never reaches the page."""

import csv
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from mtg_gate.eval import labels as L
from mtg_gate.eval import review_app as RA


@pytest.fixture
def packet(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LABELS_DIR", tmp_path)
    with (tmp_path / "review_dev.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=L.REVIEW_COLS)
        w.writeheader()
        w.writerow({"n": 1, "item_id": "a", "part": "random", "human_correct": "", "human_notes": ""})
        w.writerow({"n": 2, "item_id": "b", "part": "disagree", "human_correct": "y", "human_notes": "ok"})
    return tmp_path


def test_save_answer_updates_one_row_and_keeps_others(packet):
    RA.save_answer("dev", "a", "N", "  draft says sorcery speed  ")
    rows = RA.read_rows("dev")
    assert rows[0]["human_correct"] == "n" and rows[0]["human_notes"] == "draft says sorcery speed"
    assert rows[1]["human_correct"] == "y" and rows[1]["human_notes"] == "ok"
    assert list(rows[0]) == L.REVIEW_COLS
    RA.save_answer("dev", "a", "?")
    assert RA.read_rows("dev")[0]["human_correct"] == "?"
    assert L._parse_human("?") == L.CANT_TELL                     # audit reads it the same way


def test_save_answer_rejects_bad_input(packet):
    with pytest.raises(ValueError):
        RA.save_answer("dev", "a", "maybe")
    with pytest.raises(KeyError):
        RA.save_answer("dev", "zzz", "y")
    assert RA.read_rows("dev")[0]["human_correct"] == ""            # unchanged


def test_server_serves_items_and_saves(packet):
    entries = [{"item_id": "a", "n": 1, "answer": "", "notes": "", "question": "Q?",
                "gold": "Yes", "verdict": "No"}]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RA.make_handler("dev", entries))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Judge audit — dev" in page and "Official answer" in page
        got = json.loads(urllib.request.urlopen(base + "/api/items").read())
        assert got[0]["item_id"] == "a"
        req = urllib.request.Request(base + "/api/answer", method="POST",
                                     data=json.dumps({"item_id": "a", "answer": "n",
                                                      "notes": "x"}).encode())
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
        assert RA.read_rows("dev")[0]["human_correct"] == "n" and entries[0]["answer"] == "n"
        bad = urllib.request.Request(base + "/api/answer", method="POST",
                                     data=json.dumps({"item_id": "a", "answer": "bogus"}).encode())
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        srv.shutdown()


def test_entries_never_include_judge_output():
    import inspect
    src = inspect.getsource(L.review_entries)
    assert "correct" not in src.replace("Does the", "") and "rationale" not in src
