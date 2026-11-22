"""A local, one-item-at-a-time interface for the human judge audit.

``mtg-gate review --split dev`` serves a page on 127.0.0.1 only. Each item shows the official
answer next to the pipeline's answer, with the official source text underneath, so the
reviewer compares two statements instead of solving the rules question. Answers (y / n / ?
and an optional note) are written straight into ``data/labels/review_<split>.csv``, the
same file ``mtg-gate label --audit`` reads. The judge's verdict is never sent to the page.
Free: no API calls.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mtg_gate.eval.labels import REVIEW_COLS, review_csv_path, review_entries

ANSWERS = {"y", "n", "?", ""}


def read_rows(split: str) -> list[dict]:
    with review_csv_path(split).open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(split: str, rows: list[dict]) -> None:
    """Atomic rewrite, so a crash mid-save can't leave a half-written CSV."""
    path = review_csv_path(split)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".csv.tmp")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in REVIEW_COLS})
    os.replace(tmp, path)


def save_answer(split: str, item_id: str, answer: str, notes: str = "") -> dict:
    answer = (answer or "").strip().lower()
    if answer not in ANSWERS:
        raise ValueError(f"answer must be one of y / n / ? / blank, got {answer!r}")
    rows = read_rows(split)
    for r in rows:
        if r["item_id"] == item_id:
            r["human_correct"], r["human_notes"] = answer, (notes or "").strip()
            write_rows(split, rows)
            return r
    raise KeyError(item_id)


def load_entries(split: str) -> list[dict]:
    """Review entries in packet order, with any answers already saved."""
    from mtg_gate.data import CARDS_PATH, RULES_PATH, load_chunks
    from mtg_gate.data.cards import CardIndex
    from mtg_gate.eval.dataset import load_items
    from mtg_gate.pipeline.record import load_records
    from mtg_gate.pipeline.run import RECORDS_DIR

    rows = read_rows(split)
    items = {i.id: i for i in load_items(split=split)}
    recs = {r.item_id: r for r in load_records(RECORDS_DIR / f"{split}.jsonl")}
    cards = CardIndex.load(CARDS_PATH) if CARDS_PATH.exists() else None
    parts = {r["item_id"]: r["part"] for r in rows}
    entries = review_entries(items, recs, parts, load_chunks(RULES_PATH), cards)
    saved = {r["item_id"]: r for r in rows}
    for k, e in enumerate(entries, 1):
        e["n"] = k
        e["answer"] = saved[e["item_id"]].get("human_correct", "")
        e["notes"] = saved[e["item_id"]].get("human_notes", "")
    return entries


def make_handler(split: str, entries: list[dict]):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.replace("__SPLIT__", split).encode(), "text/html; charset=utf-8")
            elif self.path == "/api/items":
                self._send(200, json.dumps(entries).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/answer":
                return self._send(404, b"not found", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                save_answer(split, d["item_id"], d.get("answer", ""), d.get("notes", ""))
                for e in entries:
                    if e["item_id"] == d["item_id"]:
                        e["answer"], e["notes"] = d.get("answer", ""), d.get("notes", "")
                self._send(200, b'{"ok":true}', "application/json")
            except (ValueError, KeyError) as ex:
                self._send(400, json.dumps({"error": str(ex)}).encode(), "application/json")

        def log_message(self, *a):   # keep the terminal quiet
            pass
    return H


def serve(split: str, port: int = 8765) -> None:
    entries = load_entries(split)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(split, entries))
    done = sum(bool(e["answer"]) for e in entries)
    print(f"Review app for {split}: http://127.0.0.1:{port}/  ({done}/{len(entries)} answered; "
          f"saving to {review_csv_path(split)}). Ctrl-C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Judge audit</title>
<style>
:root{--bg:#f7f6f2;--fg:#1d1d1b;--mut:#6b6a66;--card:#fff;--line:#e2dfd7;--acc:#2f5d8a;
--src:#eef4ec;--gold:#fdf6e3;--yes:#2e8b57;--no:#c0392b;--cant:#8a8780}
@media (prefers-color-scheme:dark){:root{--bg:#151514;--fg:#ecebe7;--mut:#a3a19b;--card:#1f1f1e;
--line:#363532;--acc:#8db6de;--src:#1d2a1e;--gold:#2b2717;--yes:#5cc28a;--no:#e8796b;--cant:#9d9a93}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,system-ui,sans-serif}
.wrap{max-width:920px;margin:0 auto;padding:16px 16px 120px}
header{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:18px;margin:0}
.prog{flex:1;min-width:160px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.prog i{display:block;height:100%;background:var(--acc)}
.dots{display:flex;flex-wrap:wrap;gap:4px;margin:12px 0}
.dots button{width:26px;height:26px;border-radius:6px;border:1px solid var(--line);background:var(--card);
color:var(--mut);font-size:11px;cursor:pointer;padding:0}
.dots button.y{background:var(--yes);color:#fff;border-color:var(--yes)}
.dots button.n{background:var(--no);color:#fff;border-color:var(--no)}
.dots button.q{background:var(--cant);color:#fff;border-color:var(--cant)}
.dots button.cur{outline:2px solid var(--acc);outline-offset:1px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:12px 0}
.lbl{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin:0 0 4px}
.q{font-size:17px;font-weight:600}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:640px){.cmp{grid-template-columns:1fr}}
.cmp .card{margin:0}
.gold{background:var(--gold)} .big{font-size:20px;font-weight:700;margin:2px 0 4px}
.big.long{font-size:16px;font-weight:600}
.src{background:var(--src)}
details{margin:8px 0} summary{cursor:pointer;color:var(--acc)}
.cardtxt{border-left:3px solid var(--line);padding:2px 10px;margin:6px 0;white-space:pre-wrap}
.rule{font-size:14px;color:var(--mut);margin:4px 0;white-space:pre-wrap}
pre{white-space:pre-wrap;font:inherit;margin:0}
.bar{position:fixed;left:0;right:0;bottom:0;background:var(--card);border-top:1px solid var(--line);padding:10px 16px}
.bar .in{max-width:920px;margin:0 auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.ask{font-weight:600;flex-basis:100%}
.bar button{font:inherit;font-weight:600;padding:8px 14px;border-radius:8px;border:2px solid var(--line);
background:var(--card);color:var(--fg);cursor:pointer}
.bar button.sel{color:#fff} .b-y.sel{background:var(--yes);border-color:var(--yes)}
.b-n.sel{background:var(--no);border-color:var(--no)} .b-q.sel{background:var(--cant);border-color:var(--cant)}
.bar input{flex:1;min-width:140px;font:inherit;padding:8px 10px;border-radius:8px;border:1px solid var(--line);
background:var(--bg);color:var(--fg)}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 4px;color:var(--mut)}
.nav{color:var(--mut);font-size:13px}
.status{font-size:13px;color:var(--mut)}
.help{color:var(--mut);font-size:14px}
</style></head><body><div class="wrap">
<header><h1>Judge audit — __SPLIT__</h1><div class="prog"><i id="pbar"></i></div>
<span id="ptxt" class="status"></span></header>
<p class="help">You're not solving the rules question. Compare the <b>pipeline's answer</b> with the
<b>official answer</b>, using the official text below them as the tie-breaker. Judge verdicts are
hidden on purpose.</p>
<div class="dots" id="dots"></div>
<div id="item"></div>
</div>
<div class="bar"><div class="in">
<span class="ask">Does the pipeline's answer reach the same conclusion as the official one, without
reasoning that contradicts it?</span>
<button class="b-y" data-a="y">Yes <kbd>Y</kbd></button>
<button class="b-n" data-a="n">No <kbd>N</kbd></button>
<button class="b-q" data-a="?">Can't tell <kbd>?</kbd></button>
<input id="notes" placeholder="Optional note (why), saved with your answer">
<span class="nav"><kbd>←</kbd> <kbd>→</kbd> move · <span id="saved" class="status"></span></span>
</div></div>
<script>
let items=[],cur=0;
const $=s=>document.querySelector(s);
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;
  if(text!=null)e.textContent=text;return e}
function block(label,cls,children){const c=el('div','card '+(cls||''));c.append(el('div','lbl',label));
  children.forEach(x=>c.append(x));return c}
function render(){
  const it=items[cur],box=$('#item');box.replaceChildren();
  box.append(block('Question '+it.n+' of '+items.length,'',[el('div','q',it.question)]));
  const cmp=el('div','cmp');
  const big=t=>el('div',(t||'').length>60?'big long':'big',t);
  cmp.append(block('Official answer','gold',[big(it.gold)]));
  cmp.append(block("Pipeline's answer",'',[big(it.verdict)]));
  box.append(cmp);
  if(it.source) box.append(block('Official text this comes from — '+it.source_kind,'src',[el('pre','',it.source)]));
  else box.append(el('div','lbl','Official answer source: '+it.source_kind));
  const more=el('div','card');
  const d1=el('details');d1.append(el('summary','',"Pipeline's reasoning (check it doesn't contradict the official text)"),
    el('pre','',it.explanation));d1.open=true;more.append(d1);
  if(it.cards.length){const d2=el('details');d2.append(el('summary','','Cards ('+it.cards.length+')'));
    it.cards.forEach(c=>{const x=el('div','cardtxt');x.append(el('b','',c.name+'  '),el('span','nav',c.line),
      el('div','',c.text));d2.append(x)});more.append(d2)}
  if(it.rules.length){const d3=el('details');d3.append(el('summary','','Rules referenced ('+it.rules.length+')'));
    it.rules.forEach(r=>d3.append(el('div','rule','CR '+r.id+' — '+r.text)));more.append(d3)}
  box.append(more);
  document.querySelectorAll('.bar button').forEach(b=>b.classList.toggle('sel',b.dataset.a===it.answer));
  $('#notes').value=it.notes||'';$('#saved').textContent=it.answer?'saved':'';
  dots();window.scrollTo(0,0)}
function dots(){const d=$('#dots');d.replaceChildren();
  items.forEach((it,i)=>{const b=el('button',{y:'y',n:'n','?':'q'}[it.answer]||'',String(it.n));
    if(i===cur)b.classList.add('cur');b.title=it.part;b.onclick=()=>{cur=i;render()};d.append(b)});
  const done=items.filter(x=>x.answer).length;
  $('#pbar').style.width=(100*done/items.length)+'%';$('#ptxt').textContent=done+' / '+items.length+' answered'}
async function answer(a){const it=items[cur];const notes=$('#notes').value;
  const r=await fetch('/api/answer',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({item_id:it.item_id,answer:a,notes})});
  if(!r.ok){$('#saved').textContent='NOT saved — is the server still running?';return}
  it.answer=a;it.notes=notes;
  const next=items.findIndex((x,i)=>i>cur&&!x.answer);
  if(next>=0){cur=next;render()}else{render();$('#saved').textContent=
    items.every(x=>x.answer)?'All answered — you can close this tab.':'saved'}}
async function saveNote(){const it=items[cur];if(!it.answer)return;
  await fetch('/api/answer',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({item_id:it.item_id,answer:it.answer,notes:$('#notes').value})});
  it.notes=$('#notes').value;$('#saved').textContent='note saved'}
document.querySelectorAll('.bar button').forEach(b=>b.onclick=()=>answer(b.dataset.a));
$('#notes').addEventListener('change',saveNote);
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT'){if(e.key==='Escape'||e.key==='Enter')e.target.blur();return}
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const k=e.key.toLowerCase();
  if(k==='y'||k==='n'||k==='?'){e.preventDefault();answer(k)}
  else if(e.key==='ArrowRight'&&cur<items.length-1){cur++;render()}
  else if(e.key==='ArrowLeft'&&cur>0){cur--;render()}});
fetch('/api/items').then(r=>r.json()).then(d=>{items=d;
  const first=items.findIndex(x=>!x.answer);cur=first>=0?first:0;render()});
</script></body></html>"""
