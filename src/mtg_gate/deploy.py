"""The deployed answer/escalate gate, plus its decision log.

``config/<gate>_gate.json`` fixes the gate, its model, the raw cut-off and (for Jev) a Platt
calibrator. Since 2026-12-10 the default is ``config/verify_gate.json``: an Opus 5.5 verifier
that re-derives the answer without the gold, cut-off chosen on the live v2 tune half
(``reports/live_verifier.md``). ``config/jev_gate.json`` (written by ``mtg-gate threshold
--choose``) is kept for comparison. ``DeployedGate.decide`` scores one
pipeline record and returns *answer* or *escalate*:

* answer when the raw score is at least the cut-off. The comparison uses the **raw** score,
  exactly as the cut-off was chosen; the calibrated probability is only for display and logs;
* **fail safe**: no draft, a gate error, or a provider model that is not the one the
  cut-off was fit on all escalate, with the reason logged;
* a small, deterministic share of *answered* questions is flagged for a spot check. Reviews
  of escalations alone can never reveal wrong answers the gate let through; spot checks can.

Every decision is appended to ``data/decisions/log.jsonl``. Human verdicts go to
``reviews.jsonl`` (the latest per item wins). ``summarize`` joins the two: escalation rate
against what test predicted, how many escalations were really wrong, the leak rate seen in
spot checks, and the reviewed items as new labels for the next eval.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from mtg_gate.data import DATA_DIR
from mtg_gate.gates.base import GateError
from mtg_gate.pipeline.record import PipelineRecord

CONFIG_PATH = Path("config") / "verify_gate.json"
JEV_CONFIG_PATH = Path("config") / "jev_gate.json"
DECISIONS_DIR = DATA_DIR / "decisions"
LOG_PATH = DECISIONS_DIR / "log.jsonl"
REVIEWS_PATH = DECISIONS_DIR / "reviews.jsonl"
SPOT_CHECK_RATE = 0.02


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def calibrate(p: float, platt: dict) -> float:
    """Apply the stored Platt parameters (same maths as metrics.Platt.predict). No
    calibrator (``None``) means the score is reported as is."""
    if platt is None:
        return float(p)
    if "const" in platt:
        return float(platt["const"])
    x = p
    if platt.get("on_logit", True):
        q = min(max(p, 1e-6), 1 - 1e-6)
        x = math.log(q / (1 - q))
    return 1 / (1 + math.exp(-(platt["a"] * x + platt["b"])))


def spot_check(item_id: str, rate: float = SPOT_CHECK_RATE) -> bool:
    """Deterministic per item, so a re-run flags the same questions."""
    h = int(hashlib.sha256(f"spot:{item_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def live_item(question: str, cards: list[str] = (), qid: str = "", topic: str = "",
              reference: str = ""):
    """A new player question as an EvalItem: nothing held out, no gold label yet.
    ``reference`` is an unverified expected answer, kept only to speed up human review."""
    from mtg_gate.eval.dataset import EvalItem
    q = question.strip()
    if not q:
        raise ValueError("empty question")
    qid = qid or "q-" + hashlib.sha256(q.encode()).hexdigest()[:10]
    return EvalItem(id=qid, question=q, cards=[c.strip() for c in cards if c.strip()],
                    gold_answer=reference.strip(), answer_type="", gold_rules=[], topic=topic,
                    difficulty=0, source="live", source_ref={"kind": "none", "passage": ""},
                    split="live", generator_meta={})


def load_questions(path: Path) -> list:
    """JSONL, one question per line: {question, cards?, id?, topic?, reference?}."""
    out, seen = [], set()
    for n, line in enumerate(path.open(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        it = live_item(r["question"], r.get("cards", []), r.get("id", ""), r.get("topic", ""),
                       r.get("reference", ""))
        if it.id in seen:
            raise ValueError(f"{path}:{n}: duplicate id {it.id}")
        seen.add(it.id)
        out.append(it)
    return out


def make_gate(cfg: dict, budget):
    """The scoring gate a config names: ``jev`` or ``verify-<model>``."""
    if cfg["gate"] == "jev":
        from mtg_gate.gates.jev import JevGate
        return JevGate(cfg["variant"], budget, model=cfg["model"])
    if cfg["gate"].startswith("verify-"):
        from mtg_gate.gates.verify import VERIFY_EFFORT, VerifierGate
        return VerifierGate(budget, model=cfg["model"], effort=cfg.get("effort", VERIFY_EFFORT))
    raise ValueError(f"unknown gate in config: {cfg['gate']!r}")


def cost_stage(cfg: dict) -> str:
    """Ledger stage prefix whose measured calls price this gate."""
    return "verify" if cfg["gate"].startswith("verify-") else ""


class DeployedGate:
    def __init__(self, cfg: dict, gate, config_sha: str = "", spot_rate: float = SPOT_CHECK_RATE):
        if getattr(gate, "name", None) != cfg["gate"]:
            raise ValueError(f"config is for gate {cfg['gate']!r}, got {getattr(gate, 'name', None)!r}")
        if getattr(gate, "model", None) != cfg["model"]:
            raise ValueError(f"config was fit on {cfg['model']!r}; gate requests {gate.model!r}")
        self.cfg, self.gate, self.config_sha, self.spot_rate = cfg, gate, config_sha, spot_rate

    @classmethod
    def load(cls, budget, path: Path = CONFIG_PATH, **kw) -> DeployedGate:
        raw = path.read_bytes()
        cfg = json.loads(raw)
        return cls(cfg, make_gate(cfg, budget), hashlib.sha256(raw).hexdigest()[:12], **kw)

    def decide(self, rec: PipelineRecord) -> dict:
        c = self.cfg
        d = {"ts": _now(), "item_id": rec.item_id, "question": rec.question,
             "verdict": rec.draft.verdict if rec.draft else None,
             "explanation": rec.draft.explanation if rec.draft else None,
             "gate": c["gate"], "model": c["model"], "threshold": c["threshold"],
             "operating_point": c.get("operating_point"), "config_sha": self.config_sha,
             "p_raw": None, "p_calibrated": None, "model_returned": None,
             "cost_usd": 0.0, "cached": None, "reason": None, "spot_check": False,
             "verifier_verdict": None, "verifier_conclusion": None}
        if rec.draft is None:
            return {**d, "decision": "escalate", "reason": "no draft answer",
                    "needs_review": True}
        try:
            r = self.gate.score(rec)
        except GateError as e:
            return {**d, "decision": "escalate", "reason": f"gate error: {e}", "needs_review": True}
        returned = r.raw.get("model") or c["model"]
        d.update(p_raw=r.p_correct,
                 p_calibrated=round(calibrate(r.p_correct, c.get("platt")), 4),
                 verifier_verdict=r.raw.get("draft_verdict"),
                 verifier_conclusion=r.raw.get("own_conclusion"),
                 model_returned=returned, cached=r.raw.get("cached"),
                 # a cache hit carries the original call's cost; nothing was spent now
                 cost_usd=0.0 if r.raw.get("cached") else (r.cost_usd or 0.0))
        if returned != c["model"]:
            d.update(decision="escalate",
                     reason=f"provider answered with {returned}, cut-off was fit on {c['model']}")
        elif r.p_correct >= c["threshold"]:
            d.update(decision="answer", reason="score at or above cut-off",
                     spot_check=spot_check(rec.item_id, self.spot_rate))
        else:
            d.update(decision="escalate", reason="score below cut-off")
        d["needs_review"] = d["decision"] == "escalate" or d["spot_check"]
        return d


# ------------------------------------------------------------------ logs

def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_decision(d: dict, path: Path = LOG_PATH) -> None:
    _append(path, d)


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()] if path.exists() else []


def latest_decisions(path: Path = LOG_PATH) -> dict[str, dict]:
    """Latest decision per item (a re-gated item replaces its earlier decision)."""
    return {d["item_id"]: d for d in _read(path)}


def record_review(item_id: str, answer: str, notes: str = "", path: Path = REVIEWS_PATH,
                  log: Path = LOG_PATH) -> dict:
    """A human verdict on the pipeline's draft answer: y (correct), n (wrong), ? (can't tell)."""
    a = answer.strip().lower()
    if a not in ("y", "n", "?"):
        raise ValueError("answer must be y, n or ?")
    if item_id not in latest_decisions(log):
        raise KeyError(f"no logged decision for {item_id!r}")
    row = {"ts": _now(), "item_id": item_id,
           "draft_correct": {"y": True, "n": False, "?": None}[a], "notes": notes.strip()}
    _append(path, row)
    return row


def summarize(log: Path = LOG_PATH, reviews: Path = REVIEWS_PATH) -> dict:
    from mtg_gate.eval.labels import wilson
    dec = latest_decisions(log)
    rev = {r["item_id"]: r for r in _read(reviews)}
    ds = list(dec.values())
    n = len(ds)
    esc = [d for d in ds if d["decision"] == "escalate"]
    spot = [d for d in ds if d["spot_check"]]
    reasons: dict[str, int] = {}
    for d in esc:
        key = d["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1

    def verdicts(group):
        got = [rev[d["item_id"]]["draft_correct"] for d in group if d["item_id"] in rev]
        return {"reviewed": len(got), "wrong": sum(g is False for g in got),
                "correct": sum(g is True for g in got), "cant_tell": sum(g is None for g in got)}

    ve, vs = verdicts(esc), verdicts(spot)
    # Answered questions reviewed outside the random sample (someone noticed them). Real
    # leaks, but a biased sample, so they are listed and kept out of the leak rate.
    other = [d for d in ds if d["decision"] == "answer" and not d["spot_check"]]
    vo = verdicts(other)
    known_leaks = [d["item_id"] for d in other
                   if d["item_id"] in rev and rev[d["item_id"]]["draft_correct"] is False]
    judged = vs["wrong"] + vs["correct"]
    pending = [d["item_id"] for d in ds if d["needs_review"] and d["item_id"] not in rev]
    labels = [{"item_id": i, "question": dec[i]["question"], "verdict": dec[i]["verdict"],
               "draft_correct": r["draft_correct"], "gate_decision": dec[i]["decision"],
               "p_raw": dec[i]["p_raw"], "topic": dec[i].get("topic"),
               "source": dec[i].get("source", "records"), "notes": r["notes"]}
              for i, r in rev.items() if i in dec and r["draft_correct"] is not None]
    return {"n_decisions": n, "n_answered": n - len(esc), "n_escalated": len(esc),
            "escalation_rate": len(esc) / n if n else None,
            "escalation_reasons": reasons, "n_spot_checks": len(spot),
            "escalations_reviewed": ve, "spot_checks_reviewed": vs,
            "other_answered_reviewed": vo, "known_leaks": known_leaks,
            "leak_rate": vs["wrong"] / judged if judged else None,
            "leak_rate_95ci": list(wilson(vs["wrong"], judged)) if judged else None,
            "pending_review": pending, "new_labels": labels,
            "cost_usd": sum(d.get("cost_usd") or 0 for d in ds),
            "config_shas": sorted({d["config_sha"] for d in ds})}
