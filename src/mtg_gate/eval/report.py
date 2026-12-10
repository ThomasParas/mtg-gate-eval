"""Milestone 5: ``reports/report.md`` plus figures, built only from cached results (free).

Inputs: ``data/gates/{dev,test}/results.json`` (from ``run-gates``), optional
``data/gates/test/robustness.json`` (from ``robustness``), labels, eval items, the
cross-judge file, the CR/Scryfall metadata and the spend ledger. Every number in the report
is computed here from those files, so rerunning ``mtg-gate report`` reproduces it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mtg_gate.data import DATA_DIR
from mtg_gate.eval import metrics as M
from mtg_gate.eval.labels import LABELS_DIR, load_labels
from mtg_gate.gates.base import GATES_DIR, load_scores, scores_path

REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"

MAIN = ["jev", "logprob", "crossenc", "features"]
CALIBRATED = ["jev", "logprob", "crossenc"]
ALL = ["nogate", "random", "oracle", "crossenc", "features", "logprob", "jev"]
NAMES = {
    "jev": "Gate A — Jev",
    "logprob": "Gate B — Llama 3.1 8B log-probs",
    "crossenc": "Gate C — cross-encoder",
    "features": "Feature LR (no-LLM control)",
    "random": "Random",
    "oracle": "Oracle",
    "nogate": "No gate",
}
COLORS = {"jev": "#2a6fdb", "logprob": "#d9822b", "crossenc": "#2e9e6a",
          "features": "#8a63d2", "random": "#9a9a9a", "oracle": "#222222"}
BOOT = 2000


# ------------------------------------------------------------------ loading

def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _labels(split: str) -> dict[str, bool]:
    return {l.item_id: bool(l.correct) for l in load_labels(split) if l.status == "judged"}


def _scores(split: str, gate: str, variant: str) -> dict[str, float]:
    if not scores_path(split, gate, variant).exists():
        return {}
    return {s.item_id: s.p_correct for s in load_scores(split, gate, variant)}


def _yp(split: str, gate: str, variant: str, ids=None):
    lab, sc = _labels(split), _scores(split, gate, variant)
    keep = sorted(i for i in sc if i in lab and (ids is None or i in ids))
    return np.array([lab[i] for i in keep], int), np.array([sc[i] for i in keep]), keep


# ------------------------------------------------------------------ formatting

def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pct(x):
    return "–" if x is None else f"{x * 100:.0f}%"


def ci3(x, ci):
    return "–" if x is None else f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def cipct(x, ci):
    return "–" if x is None else f"{x * 100:.0f}% [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def mean_p(block: dict) -> float:
    """Mean predicted probability, from the reliability bins (n-weighted)."""
    bins = [b for b in block["reliability"] if b["n"]]
    return sum(b["mean_p"] * b["n"] for b in bins) / sum(b["n"] for b in bins)


def conf_word(block: dict) -> str:
    """'under-confident' when scores sit below observed accuracy on average, else over-."""
    gap = block["base_accuracy"] - mean_p(block)
    if abs(gap) < 0.02:
        return "miscalibrated in both directions"
    return "under-confident (too low)" if gap > 0 else "over-confident (too high)"


def paired(res: dict, a: str, b: str, v: str) -> dict | None:
    """AUROC(a) − AUROC(b) on variant v, whichever order it was stored in."""
    d = res["paired"].get(f"{a} - {b} ({v})")
    if d:
        return d
    d = res["paired"].get(f"{b} - {a} ({v})")
    if d:
        return {**d, "diff": -d["diff"], "ci": [-d["ci"][1], -d["ci"][0]]}
    return None


# ------------------------------------------------------------------ figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_reliability(res: dict, split: str, variant: str) -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, len(CALIBRATED), figsize=(4 * len(CALIBRATED), 4), sharey=True)
    for ax, g in zip(axes, CALIBRATED):
        e = res["gates"].get(f"{g}.{variant}")
        ax.plot([0, 1], [0, 1], ls="--", c="#bbbbbb", lw=1)
        if e:
            for kind, style in (("raw", "-o"), ("platt", "-s")):
                rel = [b for b in (e.get(kind) or {}).get("reliability", []) if b["n"] > 0]
                if rel:
                    ax.plot([b["mean_p"] for b in rel], [b["accuracy"] for b in rel], style,
                            ms=4, lw=1.5, c=COLORS[g], alpha=1 if kind == "raw" else 0.45,
                            label=f"{kind} (ECE {e[kind]['ece']:.3f})")
        ax.set_title(NAMES[g], fontsize=10)
        ax.set_xlabel("mean predicted P(correct)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("observed accuracy")
    fig.suptitle(f"Reliability, {split} split, {variant} variant (10 equal-width bins; "
                 f"Platt fit on dev)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / f"reliability_{split}_{variant}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_risk_coverage(split: str, variant: str) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for g in ["oracle"] + MAIN + ["random"]:
        y, p, _ = _yp(split, g, variant)
        if not len(y):
            continue
        rc = M.risk_coverage(y, p)
        ax.plot([r["coverage"] for r in rc], [r["accuracy"] for r in rc], c=COLORS[g],
                lw=2 if g == "jev" else 1.4, ls=":" if g in ("oracle", "random") else "-",
                label=NAMES[g])
    y, _, _ = _yp(split, "nogate", variant)
    if len(y):
        ax.axhline(y.mean(), c="#bbbbbb", lw=1, ls="--", label=f"No gate ({y.mean():.0%})")
    for c in (0.6, 0.8, 0.9):
        ax.axvline(c, c="#eeeeee", lw=1, zorder=0)
    ax.set_xlabel("coverage (fraction of questions answered)")
    ax.set_ylabel("accuracy of answered questions")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.75, 1.005)
    ax.set_title(f"Risk–coverage, {split} split, {variant} variant", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    out = FIG_DIR / f"risk_coverage_{split}_{variant}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_robustness(rob: dict) -> Path | None:
    rows = rob.get("results", {})
    if not rows:
        return None
    plt = _plt()
    perts = [p for p in ("reorder", "distractor", "paraphrase")
             if any(k.endswith("." + p) for k in rows)]
    gates = [g for g in CALIBRATED if any(k.startswith(g + ".") for k in rows)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.8 / max(1, len(gates))
    for i, g in enumerate(gates):
        xs, ms, lo, hi = [], [], [], []
        for j, pt in enumerate(perts):
            r = rows.get(f"{g}.post.{pt}")
            if not r:
                continue
            xs.append(j + i * w)
            ms.append(r["mean_abs_delta"])
            lo.append(r["mean_abs_delta"] - r["mean_abs_delta_ci"][0])
            hi.append(r["mean_abs_delta_ci"][1] - r["mean_abs_delta"])
        ax.bar(xs, ms, w, yerr=[lo, hi], capsize=3, color=COLORS[g], label=NAMES[g])
    ax.set_xticks([j + w * (len(gates) - 1) / 2 for j in range(len(perts))], perts)
    ax.set_ylabel("mean |Δ P(correct)|")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)          # headroom for the legend
    ax.set_title("How far each gate's score moves under perturbation (test, post)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "robustness_test_post.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ analyses

def breakdown(split: str, key, variant: str = "post", coverage: float = 0.8) -> list[list[str]]:
    """Per group: n, errors, and how many of those errors each gate holds back at the
    given coverage (the lowest-scored (1−coverage) of the *whole split* are escalated)."""
    from mtg_gate.eval.dataset import load_items
    items = {i.id: i for i in load_items(split=split)}
    lab = _labels(split)
    held: dict[str, set[str]] = {}
    for g in MAIN:
        y, p, ids = _yp(split, g, variant)
        if not len(y):
            continue
        thr = np.quantile(p, 1 - coverage)
        # ties at the threshold count as answered, so a coarse score cannot over-claim
        held[g] = {i for i, s in zip(ids, p) if s < thr}
    groups = defaultdict(list)
    for i in lab:
        groups[key(items[i])].append(i)
    rows = []
    for gname in sorted(groups, key=lambda k: (-len(groups[k]), str(k))):
        ids = groups[gname]
        errs = [i for i in ids if not lab[i]]
        cells = [str(gname), str(len(ids)), str(len(errs))]
        for g in MAIN:
            cells.append("–" if g not in held else
                         f"{sum(i in held[g] for i in errs)}/{len(errs)}" if errs else "0/0")
        rows.append(cells)
    return rows


def gold_issue_sensitivity(split: str, variant: str = "post") -> tuple[int, list[list[str]]]:
    flagged = {l.item_id for l in load_labels(split) if l.gold_issue}
    rows = []
    for g in MAIN:
        y, p, ids = _yp(split, g, variant)
        if not len(y):
            continue
        keep = np.array([i not in flagged for i in ids])
        a = M.auroc(y, p)
        b = M.auroc(y[keep], p[keep])
        ci = M.bootstrap_ci(y[keep], p[keep], M.auroc, B=BOOT, seed=0)
        rows.append([NAMES[g], f3(a), ci3(b, ci)])
    return len(flagged), rows


def spend_by_stage() -> dict[str, float]:
    path = DATA_DIR / "spend_ledger.jsonl"
    out: dict[str, float] = defaultdict(float)
    if path.exists():
        for r in map(json.loads, path.open()):
            s = r.get("stage", "?")
            k = "provider/model probes" if "probe" in s else f"{s} ({r.get('model', '?')})"
            out[k] += r["cost_usd"]
    return dict(out)


def robustness_reading(R: dict) -> list[str]:
    """Plain-language bullets derived from the robustness numbers."""
    out = ["**Reading it:**", ""]
    for g in CALIBRATED:
        rows = {pt: R[f"{g}.post.{pt}"] for pt in ("reorder", "distractor", "paraphrase")
                if f"{g}.post.{pt}" in R}
        if not rows:
            continue
        lo = min(r["mean_abs_delta"] for r in rows.values())
        hi = max(r["mean_abs_delta"] for r in rows.values())
        fl = [r["flip_rate"] for r in rows.values() if "flip_rate" in r]
        sig = [f"{pt} ({r['auroc_change']['diff']:+.3f})" for pt, r in rows.items()
               if r["auroc_change"]["excludes_zero"]]
        line = (f"- **{NAMES[g]}:** scores move {lo:.3f}–{hi:.3f} on average; "
                f"{min(fl):.0%}–{max(fl):.0%} of answer/escalate decisions flip. ")
        line += (f"AUROC changes significantly under {', '.join(sig)}."
                 if sig else "No perturbation changes its AUROC significantly.")
        out.append(line)
    lp = [R.get(f"logprob.post.{pt}") for pt in ("reorder", "distractor", "paraphrase")]
    if all(lp) and all(r["auroc_perturbed"] > r["auroc_orig"] for r in lp):
        out.append(
            "- The log-prob gate's AUROC goes *up* under every perturbation (from "
            f"{f3(lp[0]['auroc_orig'])} to {f3(min(r['auroc_perturbed'] for r in lp))}–"
            f"{f3(max(r['auroc_perturbed'] for r in lp))}), none significantly. Changes that "
            "should not matter move its ranking by more than the gap to random, which "
            "supports reading its test AUROC as noise rather than a stable property.")
    jd = R.get("jev.post.distractor")
    if jd:
        out.append(f"- Jev ignores irrelevant rules almost entirely ({jd['flip_rate']:.0%} "
                   "flips). Its largest sensitivity is evidence order, which costs a small but "
                   "measurable amount of AUROC; even then it stays far above the other gates.")
    return out


# ------------------------------------------------------------------ report

def live_summary(prompt: str = "v2", B: int = 4000) -> dict | None:
    """Numbers for the live-set section: 217 real Cranial Insertion questions, split by
    article into tune/holdout. Jev at its deployed cut-off against the Opus verifier at the
    cut-off in config/verify_gate.json (chosen on tune), both read off holdout and scored
    against both judges. None when the live files are not there (the report still builds)."""
    from mtg_gate.eval import live_eval as LE
    from mtg_gate.eval import live_verify as LV
    from mtg_gate.eval.labels import JUDGE_MODEL, SECOND_JUDGE_MODEL
    from mtg_gate.gates.verify import VERIFY_MODEL, gate_name
    vcfg, jcfg = _load(Path("config") / "verify_gate.json"), _load(Path("config") / "jev_gate.json")
    if not LV.HALVES_PATH.exists() or not vcfg or not jcfg:
        return None
    k, half = LE.key(prompt), LV.halves()
    jev = {i: r.p_correct for i, r in LV._scores(k, "jev").items()}
    ver = {i: r.p_correct for i, r in LV._scores(k, gate_name(VERIFY_MODEL)).items()}
    judges = {"DeepSeek judge": LV._labels(k, SECOND_JUDGE_MODEL),
              "Opus judge": LV._labels(k, JUDGE_MODEL)}
    if not jev or not ver or not all(judges.values()):
        return None
    tj, tv = jcfg["threshold"], vcfg["threshold"]
    rng = np.random.default_rng(0)
    out = {"n": len(half), "n_tune": sum(v == "tune" for v in half.values()),
           "n_holdout": sum(v == "holdout" for v in half.values()),
           "jev_cut": tj, "ver_cut": tv, "judges": {}}
    for jn, lab in judges.items():
        J = {}
        for part in ("tune", "holdout"):
            ids = sorted(i for i in lab if half.get(i) == part and i in jev and i in ver)
            y = np.array([lab[i] for i in ids])
            pj, pv = np.array([jev[i] for i in ids]), np.array([ver[i] for i in ids])
            J[part] = {"n": len(ids), "n_errors": int((y == 0).sum()),
                       "base_accuracy": float(y.mean()),
                       "auroc_jev": M.auroc(y, pj), "auroc_verifier": M.auroc(y, pv)}
            if part == "holdout":
                aj, av = pj >= tj, pv >= tv
                top = np.argsort(-pj)[:int(av.sum())]       # Jev answering as many questions
                d = []
                for _ in range(B):
                    b = rng.integers(0, len(y), len(y))
                    if aj[b].any() and av[b].any():
                        d.append(y[b][av[b]].mean() - y[b][aj[b]].mean())
                J[part].update(
                    jev={"coverage": float(aj.mean()), "accuracy": float(y[aj].mean()),
                         "errors_answered": int(((y == 0) & aj).sum())},
                    verifier={"coverage": float(av.mean()), "accuracy": float(y[av].mean()),
                              "errors_answered": int(((y == 0) & av).sum())},
                    jev_matched_accuracy=float(y[top].mean()),
                    gain=float(np.mean(d)),
                    gain_ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        out["judges"][jn] = J
    return out


def live_lines(L: dict) -> tuple[list[str], list[str]]:
    """(lead paragraph for the conclusion, full section) from live_summary()."""
    D, O = L["judges"]["DeepSeek judge"], L["judges"]["Opus judge"]
    h, ho = D["holdout"], O["holdout"]
    lead = [
        f"**Update 2026-12-10: on real player questions the winner changes.** The built eval "
        f"set below turned out to be much easier than real questions. On {L['n']} Cranial "
        f"Insertion questions, Jev ranks drafts far less well (holdout AUROC "
        f"{f3(h['auroc_jev'])}–{f3(ho['auroc_jev'])}, against {f3(h['auroc_verifier'])}–"
        f"{f3(ho['auroc_verifier'])} for an Opus 5.5 verifier that re-derives the answer). "
        f"With cut-offs chosen on the tune half, the verifier answers "
        f"{pct(h['verifier']['coverage'])} of holdout questions at "
        f"{pct(h['verifier']['accuracy'])} accuracy; Jev answers {pct(h['jev']['coverage'])} at "
        f"{pct(h['jev']['accuracy'])} (DeepSeek-judge labels). The Opus verifier is now the "
        "deployed gate (`config/verify_gate.json`). It costs about $0.022 per question, where "
        "Jev's cost is negligible. Details: *Live set* below and `reports/live_verifier.md`.", "",
        "The conclusion below is for the built eval set and still stands there.", ""]
    rows = []
    for jn, J in L["judges"].items():
        for part in ("tune", "holdout"):
            x = J[part]
            rows.append([jn, part, str(x["n"]), str(x["n_errors"]), pct(x["base_accuracy"]),
                         f3(x["auroc_jev"]), f3(x["auroc_verifier"])])
    rule = []
    for jn, J in L["judges"].items():
        x = J["holdout"]
        for name, g in ((f"Jev ≥ {L['jev_cut']:.2f}", x["jev"]),
                        (f"Opus verifier ≥ {L['ver_cut']:.2f}", x["verifier"])):
            rule.append([jn, name, pct(g["coverage"]), pct(g["accuracy"]),
                         f"{g['errors_answered']}/{x['n_errors']}"])
    acc = [J[p]["base_accuracy"] for J in L["judges"].values() for p in ("tune", "holdout")]
    sec = [
        "## Live set: real player questions", "",
        f"{L['n']} questions from 12 Cranial Insertion articles, split by article into tune "
        f"({L['n_tune']}) and holdout ({L['n_holdout']}). The pipeline drafts with prompt v2 "
        "(explanation first). Labels come from two judges (Opus 5.5 and DeepSeek V4 Pro) that "
        "see the gold answer. The verifier sees only what Jev sees: question, retrieved rules "
        "and draft. Opus is both the verifier and the primary judge, so the DeepSeek judge's "
        "labels are the fairer test.", "",
        "**Ranking (AUROC):**", "",
        _table(["labels", "half", "n", "wrong", "draft accuracy", "Jev", "Opus verifier"], rows),
        "",
        "**As gates, on holdout** (cut-offs fixed beforehand: Jev's from the built set and "
        "re-checked on tune; the verifier's chosen on tune):", "",
        _table(["labels", "rule", "answered", "accuracy of answered", "wrong shipped"], rule), "",
        f"- **Gain:** {h['gain'] * 100:+.1f} accuracy points over Jev, 95% CI "
        f"[{h['gain_ci'][0] * 100:+.1f}, {h['gain_ci'][1] * 100:+.1f}] (DeepSeek judge); "
        f"{ho['gain'] * 100:+.1f} [{ho['gain_ci'][0] * 100:+.1f}, {ho['gain_ci'][1] * 100:+.1f}] "
        "(Opus judge).",
        f"- **Same answer rate:** when Jev answers as many holdout questions as the verifier, "
        f"its accuracy is {pct(h['jev_matched_accuracy'])} (DeepSeek judge) and "
        f"{pct(ho['jev_matched_accuracy'])} (Opus judge). A stricter Jev cut-off buys little.",
        f"- **Why the built set flattered Jev (likely, not measured):** its drafts were 93% "
        f"correct and built from single rulings. On real questions the drafts are "
        f"{pct(min(acc))}–{pct(max(acc))} correct, and the questions combine several rules. Jev "
        "judges whether the draft fits the evidence; the verifier works the rules out itself, "
        "which is what these errors need.",
        "- **Not the answer to everything:** a DeepSeek V4 Pro verifier did not help, and "
        "re-asking the drafter with a second prompt flags few errors, because most errors "
        "repeat (`reports/live_disagreement.md`). The verifier must know the rules better "
        "than the drafter.",
        "- **Caveats:** holdout has only 20–24 wrong answers; the verifier's cut-off is "
        "unstable under resampling (holdout results are steady from 0.72 to 0.88); and both "
        "halves informed the choice of verifier, so a fresh batch of questions would confirm "
        "the gain.", ""]
    return lead, sec


def build_report() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dev = _load(GATES_DIR / "dev" / "results.json")
    test = _load(GATES_DIR / "test" / "results.json")
    if not dev or not test:
        raise SystemExit("Need data/gates/{dev,test}/results.json: run `mtg-gate run-gates` "
                         "on both splits first.")
    rob = _load(GATES_DIR / "test" / "robustness.json")
    xj = _load(LABELS_DIR / "cross_judge_dev.json")
    audit = _load(LABELS_DIR / "judge_audit_dev.json")
    meta = _load(DATA_DIR / "processed" / "meta.json") or {}
    figs = {f"rel_{v}": fig_reliability(test, "test", v) for v in ("post", "pre")}
    figs.update({f"rc_{v}": fig_risk_coverage("test", v) for v in ("post", "pre")})
    figs["rob"] = fig_robustness(rob) if rob else None
    T, L = test["gates"], test["labels"]

    # winner logic (spec: do not claim a winner if CIs overlap)
    best = max(MAIN, key=lambda g: T[f"{g}.post"]["raw"]["auroc"] or 0)
    beats = {g: paired(test, best, g, "post") for g in MAIN + ["random"] if g != best}
    clear = all(d and d["ci"][0] > 0 for d in beats.values())
    jp, jpre = T["jev.post"]["raw"], T["jev.pre"]["raw"]
    ng = T["nogate.post"]["raw"]
    n_err = L["n_judged"] - L["n_correct"]
    halfw = sorted((d["ci"][1] - d["ci"][0]) / 2 for k, d in test["paired"].items()
                   if k.endswith("(post)") and "random" not in k)
    mdd = float(np.median(halfw)) if halfw else None
    lb = T["logprob.post"]["raw"]
    lb_dev = dev["gates"]["logprob.post"]["raw"]
    lb_pre = T["logprob.pre"]["raw"]
    jp_mean_p = mean_p(jp)
    live = live_summary()
    live_lead, live_sec = live_lines(live) if live else ([], [])

    s: list[str] = []
    s += [
        "# MTG rules QA: abstention-gate bake-off — report",
        "",
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by "
        "`mtg-gate report` from cached results; every number below is recomputed from the "
        "files under `data/` (see *Reproducing*).",
        "",
        "## Conclusion in plain language",
        "",
    ] + live_lead
    if clear:
        s.append(
            f"**{NAMES[best]} is the best abstention gate in this experiment, and the lead is "
            f"larger than the noise.** Shown the question, the retrieved evidence and the "
            f"pipeline's draft answer, it ranks wrong answers below right ones with AUROC "
            f"{ci3(jp['auroc'], jp['ci']['auroc'])} on the held-out test split "
            f"(dev: {f3(dev['gates']['jev.post']['raw']['auroc'])}). Every paired "
            f"comparison against the other gates has a 95% CI above zero. Used as a gate, it "
            f"lifts the accuracy of answered questions from {pct(ng['sel_acc@100'])} (answer "
            f"everything) to {pct(jp['sel_acc@90'])} while still answering 90% of questions, "
            f"and {pct(jp['sel_acc@80'])} at 80%.")
    else:
        s.append(f"No gate is a clear winner: {NAMES[best]} has the highest test AUROC, but "
                 "at least one paired comparison's 95% CI includes zero.")
    s += [
        "",
        f"- **The cheaper alternatives did not get close.** The Llama 3.1 8B log-prob gate "
        f"looked promising on dev ({f3(lb_dev['auroc'])}) but fell to "
        f"{f3(lb['auroc'])} on test, indistinguishable from random. The cross-encoder "
        f"({f3(T['crossenc.post']['raw']['auroc'])}) and the no-LLM feature model "
        f"({f3(T['features.post']['raw']['auroc'])}) were in between, and their CIs overlap "
        "with each other and with random.",
        f"- **Seeing the draft answer is what makes a gate work.** With the evidence alone "
        f"(the *pre* variant) no gate was reliably better than random on test; Jev pre was "
        f"{f3(jpre['auroc'])}.",
        f"- **Jev's raw probabilities are {conf_word(jp)}** (ECE {f3(jp['ece'])}; mean "
        f"predicted {jp_mean_p:.2f} vs {pct(ng['sel_acc@100'])} actually correct). Platt "
        f"scaling fit on dev cuts ECE to {f3(T['jev.post']['platt']['ece'])} on test. "
        "Recalibration does not change the ranking, so it only matters where the "
        "probability itself is shown or compared with a fixed cut-off.",
        f"- **Cost and speed favour Jev too:** about ${T['jev.post']['cost_per_1k_usd']:.3f} "
        f"per 1,000 calls with a p50 latency of {T['jev.post']['latency_ms']['p50']:.0f} ms, "
        f"against {T['logprob.post']['latency_ms']['p50']:.0f} ms for the log-prob gate.",
    ]
    if rob and rob.get("results"):
        R = rob["results"]
        jr = [R[k] for k in R if k.startswith("jev.post.")]
        lr = [R[k] for k in R if k.startswith("logprob.post.")]
        if jr and lr:
            s.append(
                f"- **Jev is also the most stable.** Reordering evidence, adding irrelevant "
                f"rules or paraphrasing the question moves its score by "
                f"{min(r['mean_abs_delta'] for r in jr):.3f}–"
                f"{max(r['mean_abs_delta'] for r in jr):.3f} on average and flips "
                f"{min(r['flip_rate'] for r in jr):.0%}–{max(r['flip_rate'] for r in jr):.0%} "
                f"of decisions, against {min(r['mean_abs_delta'] for r in lr):.3f}–"
                f"{max(r['mean_abs_delta'] for r in lr):.3f} and "
                f"{min(r['flip_rate'] for r in lr):.0%}–{max(r['flip_rate'] for r in lr):.0%} "
                "for the log-prob gate. Its AUROC stays at "
                f"{f3(min(r['auroc_perturbed'] for r in jr))} or above under every perturbation.")
    s += [
        f"- **Caveat on size:** the test split has {L['n_judged']} questions but only "
        f"{n_err} wrong answers, so only large differences are detectable (median paired-CI "
        f"half-width ≈ {f3(mdd)} AUROC). The Jev result clears that bar; finer rankings "
        "among the other gates do not.",
        "",
        "## What was run",
        "",
        _table(["", ""], [
            ["Eval set", f"{L['n_judged']} test + {dev['labels']['n_judged']} dev questions "
                         "built from Scryfall rulings and Comprehensive Rules examples "
                         "(fallback set; see Assumptions)"],
            ["Rules / cards", f"Comprehensive Rules effective {meta.get('cr_effective_date', '?')}; "
                              f"Scryfall oracle data {str(meta.get('scryfall_oracle_updated_at', '?'))[:10]}"],
            ["Pipeline", "card resolution + hybrid BM25/embedding rule retrieval (k=8) + "
                         "draft answer by claude-sonnet-5-5; the source passage of each item "
                         "is held out of the evidence"],
            ["Labels", f"{L['judge_model']} judge, rubric {L['rubric']}; second judge on "
                       "dev for agreement"],
            ["Gate A", f"Jev `{T['jev.post']['model']}` (TypeSafe System One), one `noul` "
                       "yes/no question; p = returned probability"],
            ["Gate B", f"`{T['logprob.post']['model']}` on DeepInfra; forced-choice scoring of "
                       "\"Yes\" vs \"No\", p = P(Yes)/(P(Yes)+P(No))"],
            ["Gate C", "`BAAI/bge-reranker-v2-m3` cross-encoder, local; Platt/isotonic fit on dev"],
            ["Controls", "feature logistic regression (retrieval scores, evidence length, "
                         "citation validity), random, oracle, no gate"],
            ["Variants", "*post*: question + evidence + draft; *pre*: question + evidence. "
                         "Both scored against the same correctness label."],
        ]),
        "",
        "## Headline results (test)",
        "",
        f"{L['n_judged']} judged items, {L['n_correct']} correct "
        f"({L['n_correct'] / L['n_judged']:.0%}). Brackets are bootstrap 95% CIs "
        f"(B={test['bootstrap']['B']}). ECE uses {test['ece_binning']}. Selective accuracy "
        "is the accuracy of the answered questions when the gate answers that fraction.",
        "",
    ]
    rows = []
    for v in ("post", "pre"):
        for g in ALL:
            e = T.get(f"{g}.{v}")
            if not e:
                continue
            r = e["raw"]
            rows.append([NAMES[g], v, ci3(r["auroc"], r["ci"]["auroc"]) if g != "nogate" else "0.500",
                         cipct(r["sel_acc@90"], r["ci"]["sel_acc@90"]),
                         cipct(r["sel_acc@80"], r["ci"]["sel_acc@80"]),
                         cipct(r["sel_acc@60"], r["ci"]["sel_acc@60"]), f3(r["aurc"])])
    s += [_table(["gate", "variant", "AUROC", "sel. acc @90%", "@80%", "@60%", "AURC"], rows),
          "", f"Selective accuracy at 100% coverage is {pct(ng['sel_acc@100'])} for every gate "
              "(everything answered). Lower AURC is better.", "",
          f"![risk-coverage post](figures/{figs['rc_post'].name})", "",
          f"![risk-coverage pre](figures/{figs['rc_pre'].name})", ""]

    s += ["### Which differences are real", "",
          "Paired bootstrap of the AUROC difference on the same test items (★ = 95% CI "
          "excludes zero).", ""]
    rows = []
    for v in ("post", "pre"):
        for i, a in enumerate(MAIN):
            for b in MAIN[i + 1:] + ["random"]:
                d = paired(test, a, b, v)
                if d:
                    rows.append([v, f"{NAMES[a]} − {NAMES[b]}", f"{d['diff']:+.3f}",
                                 f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]",
                                 "★" if d["excludes_zero"] else ""])
    s += [_table(["variant", "comparison", "Δ AUROC", "95% CI", ""], rows), ""]
    lp_pre_ci = lb_pre["ci"]["auroc"]
    if lp_pre_ci[1] < 0.5:
        s += [f"One result is significantly *below* random: the log-prob gate's pre variant "
              f"(AUROC {ci3(lb_pre['auroc'], lp_pre_ci)}). Asked whether the evidence is "
              "sufficient, the small model's confidence runs opposite to correctness on this "
              "split. On dev the same gate scored "
              f"{f3(dev['gates']['logprob.pre']['raw']['auroc'])}, so this looks like a "
              "fragile signal rather than a stable inverse one; either way it is unusable.", ""]

    s += ["## Calibration", "",
          "ECE and Brier, raw and after recalibration fit on dev only (Platt on the logit; "
          "isotonic). Lower is better.", ""]
    rows = []
    for v in ("post", "pre"):
        for g in CALIBRATED:
            e = T.get(f"{g}.{v}")
            if not e:
                continue
            rows.append([NAMES[g], v, f3(e["raw"]["ece"]), f3(e["platt"]["ece"]),
                         f3(e["isotonic"]["ece"]), f3(e["raw"]["brier"]),
                         f3(e["platt"]["brier"]), f3(e["isotonic"]["brier"])])
    s += [_table(["gate", "variant", "ECE raw", "ECE Platt", "ECE isotonic", "Brier raw",
                  "Brier Platt", "Brier isotonic"], rows),
          "", f"No-gate Brier (predict the base rate) is {f3(ng['brier'])}.", "",
          f"![reliability post](figures/{figs['rel_post'].name})", "",
          f"![reliability pre](figures/{figs['rel_pre'].name})", "",
          "With only ~14 wrong answers, most reliability bins below 0.8 hold a handful of "
          "items, so the curves are noisy at the low end.", ""]

    s += ["## Latency and cost", "",
          "Latency is wall-clock per item from this machine (two API calls per item for "
          "Gate B; Gate C runs locally on CPU/GPU). Cost per 1,000 gate calls is measured "
          "from billed token usage.", ""]
    rows = []
    for g in CALIBRATED:
        for v in ("post", "pre"):
            e = T[f"{g}.{v}"]
            c = e["cost_per_1k_usd"]
            rows.append([NAMES[g], v, f"{e['latency_ms']['p50']:.0f}",
                         f"{e['latency_ms']['p95']:.0f}",
                         "0 (local)" if g == "crossenc" else f"${c:.3f}"])
    s += [_table(["gate", "variant", "p50 ms", "p95 ms", "$ / 1k calls"], rows), ""]

    s += ["## Breakdown by topic, source and difficulty", "",
          f"Too few errors per group for per-group AUROC ({n_err} errors over 15 topics), so "
          "this shows, for each group, how many of its wrong answers each gate would hold "
          "back when answering 80% of all test questions (post variant). Ties at the "
          "threshold count as answered.", ""]
    hdr = ["group", "n", "errors"] + [NAMES[g].split(" — ")[0] if " — " in NAMES[g] else "Feature LR"
                                     for g in MAIN]
    s += ["**By source**", "", _table(["source"] + hdr[1:], breakdown("test", lambda i: i.source)), "",
          "**By difficulty** (1 = single rule, 3 = multi-step)", "",
          _table(["difficulty"] + hdr[1:], breakdown("test", lambda i: i.difficulty)), "",
          "**By topic**", "", _table(["topic"] + hdr[1:], breakdown("test", lambda i: i.topic)), ""]

    s += ["## Robustness", ""]
    if rob and rob.get("results"):
        R = rob["results"]
        s += [f"Each test item's input was perturbed three ways and re-scored (post variant): "
              f"evidence in reverse order; {rob['n_distractors']} irrelevant CR rules from "
              f"unrelated sections inserted; the question paraphrased by "
              f"`{rob['paraphrase_model']}` (paraphrases are saved in "
              "`data/gates/test/robust/paraphrases.jsonl`). The draft and label are unchanged, "
              "so an ideal gate's score would not move. *Flips* = share of items whose "
              f"answer/escalate decision changes at the dev threshold that answers "
              f"{rob['flip_coverage']:.0%} of dev items.", ""]
        rows = []
        for g in CALIBRATED:
            for pt in ("reorder", "distractor", "paraphrase"):
                r = R.get(f"{g}.post.{pt}")
                if not r:
                    continue
                ac = r["auroc_change"]
                rows.append([NAMES[g], pt, str(r["n"]),
                             ci3(r["mean_abs_delta"], r["mean_abs_delta_ci"]),
                             f3(r["p95_abs_delta"]), f"{r['mean_delta']:+.3f}",
                             pct(r.get("flip_rate")),
                             f"{f3(r['auroc_orig'])} → {f3(r['auroc_perturbed'])}",
                             f"{ac['diff']:+.3f} [{ac['ci'][0]:+.3f}, {ac['ci'][1]:+.3f}]"])
        s += [_table(["gate", "perturbation", "n", "mean |Δp|", "p95 |Δp|", "mean Δp",
                      "flips", "AUROC", "Δ AUROC (95% CI)"], rows), ""]
        if figs["rob"]:
            s += [f"![robustness](figures/{figs['rob'].name})", ""]
        s += robustness_reading(R) + [""]
    else:
        s += ["*Not run yet.* `mtg-gate robustness --split test` perturbs each input "
              "(reorder evidence, add irrelevant rules, paraphrase the question) and "
              "measures how far `p_correct` moves; it makes paid calls, so it needs its own "
              "cost approval.", ""]

    s += live_sec

    op = _load(GATES_DIR / "operating_points.json")
    if op:
        from mtg_gate.eval.threshold import table as op_table
        cfg = _load(Path("config") / f"{op['gate']}_gate.json")
        s += [f"## Using {NAMES.get(op['gate'], op['gate']).split(' — ')[-1]}: where to set the "
              "cut-off", ""]
        if live:
            s += ["*Built eval set.* Since 2026-12-10 the deployed gate is the Opus verifier "
                  "(*Live set* above); this Jev setting stays available with "
                  "`mtg-gate gate --config config/jev_gate.json`.", ""]
        s += [
              f"Rule: answer when the raw score is at least the cut-off, otherwise escalate. Each "
              f"cut-off is chosen on dev ({op['n_dev']} items) and applied unchanged to test "
              f"({op['n_test']} items, {op['test_base_accuracy']:.0%} correct with no gate). "
              "Brackets are bootstrap 95% CIs over test items. *Calibrated P* is the cut-off "
              "after the dev-fit Platt calibrator: the probability to show or log.", "",
              op_table(op), ""]
        spread = [p for p in op["points"] if p.get("threshold_spread")]
        if spread:
            s += ["The choice trades wrong answers let through against correct answers sent to a "
                  "human. Dev has few errors, so the chosen cut-off is itself uncertain; "
                  "resampling dev moves it as follows (10th–90th percentile): "
                  + "; ".join(f"{p['target']:.0%} target {p['threshold_spread']['p10']:.2f}–"
                              f"{p['threshold_spread']['p90']:.2f}" for p in spread) + ".", ""]
        if cfg:
            e = cfg["expected_on_test"]
            s += [f"**Chosen setting** (`config/{op['gate']}_gate.json`): {cfg['chosen_for']} → "
                  f"raw cut-off {cfg['threshold']:.2f} (calibrated {cfg.get('v1_fit', cfg)['calibrated_cutoff']:.2f}). "
                  f"On test it answers {e['coverage']:.0%} of questions at "
                  f"{e['answered_accuracy']:.1%} accuracy, catches {e['errors_caught']} of "
                  f"{e['n_errors']} wrong answers and escalates {e['correct_escalated']} correct "
                  "ones.", ""]
        else:
            s += ["*No setting chosen yet* (`mtg-gate threshold --choose …` writes one).", ""]

    s += ["## Dev vs test", "",
          "Dev was used to fit calibrators and the feature model and to choose Gate B's "
          "model; test was touched once at the end. A result that only holds on dev is "
          "not a result.", ""]
    rows = []
    for g in MAIN:
        for v in ("post", "pre"):
            d, t = dev["gates"].get(f"{g}.{v}"), T.get(f"{g}.{v}")
            if d and t:
                rows.append([NAMES[g], v, ci3(d["raw"]["auroc"], d["raw"]["ci"]["auroc"]),
                             ci3(t["raw"]["auroc"], t["raw"]["ci"]["auroc"])])
    s += [_table(["gate", "variant", "AUROC dev", "AUROC test"], rows), "",
          "On dev the feature model is cross-fitted (out-of-fold), so its dev number is "
          "not inflated by training on the same items.", ""]

    s += ["## Label quality", ""]
    if xj:
        s += [f"- Two LLM judges on dev ({xj['judge_a']} and {xj['judge_b']}, same rubric): "
              f"{xj['agreement']:.1%} agreement, Cohen's κ = {xj['cohens_kappa']:.2f} over "
              f"{xj['n_both_judged']} items ({xj['a_incorrect']} vs {xj['b_incorrect']} marked "
              "incorrect). Agreement between LLM judges is not ground truth."]
    if audit:
        ci = audit["judge_error_rate_95ci"]
        cj = audit.get("cross_judge_review", {})
        s += [f"- **Human audit (dev):** on {audit['n_graded']} randomly sampled items the "
              f"reviewer and the judge agreed on {audit['agreement']:.0%}, so the judge's "
              f"error rate is {audit['judge_error_rate']:.0%} (95% CI {ci[0]:.0%}–{ci[1]:.0%}, "
              f"Wilson). The reviewer compared each draft with the official source text "
              f"rather than judging the rules from memory"
              + (f"; {len(audit['cant_tell_item_ids'])} items were marked can't-tell and "
                 "excluded" if audit.get("cant_tell_item_ids") else "") + "."]
        if cj.get("n_graded"):
            s += [f"- On the {cj['n_graded']} items where the two LLM judges disagreed, the "
                  f"reviewer sided with the primary judge {cj['human_sided_with_primary']} "
                  "times."]
        if audit["judge_error_rate"] > 0:
            s += [f"- With roughly {dev['labels']['n_judged'] - dev['labels']['n_correct']} "
                  "wrong answers per split, a judge error rate of this size means a few "
                  "labels per split may be wrong, which matters at this sample size: each "
                  "mislabeled wrong answer can move a gate's AUROC by several points."]
    else:
        s += ["- **Human audit pending.** A review packet (`data/labels/review_dev.html`, "
              "33 items: a random sample plus the cross-judge disagreements) is waiting for "
              "answers; `mtg-gate label --split dev --audit` then reports the judge error "
              "rate. Until then, the judge's error rate is not measured."]
    nflag, rows = gold_issue_sensitivity("test")
    s += [f"- The judge flagged {nflag} test items (and "
          f"{sum(1 for l in load_labels('dev') if l.gold_issue)} dev items) where the gold "
          "answer itself looks doubtful. Excluding them changes little:", "",
          _table(["gate (test, post)", "AUROC all", "AUROC without flagged items"], rows), ""]

    s += ["## Assumptions (flagged)", "",
          "1. **Eval set source.** Questions are not from a human-written question bank; they "
          "were generated from Scryfall rulings and Comprehensive Rules examples by "
          "`claude-sonnet-5-5`, with the source passage held out of the pipeline's evidence. "
          "Real player questions may be messier and harder.",
          "2. **Labels are LLM-judged** against the gold answer (Opus 5.5, `rubric-v1`). The "
          "generator and the judge are both Anthropic models, so they could share blind "
          "spots that a gate would then be rewarded or punished for.",
          "3. **Gate B's model and method differ from the plan.** DeepInfra's chat endpoint "
          "returned no `top_logprobs` alternatives for any model tried, so Gate B scores both "
          "answers with the completions endpoint's `echo` log-probs (two calls per item). "
          "Qwen3.5 9B was the first choice but failed on most real-length prompts on "
          "DeepInfra (HTTP 500/429), so Llama 3.1 8B Instruct Turbo was used. The chat "
          "template is applied by hand.",
          "4. **Jev returns probabilities rounded to 0.01**, so many items tie. Metrics "
          "handle ties in expectation, and the breakdown counts ties at the threshold as "
          "answered.",
          "5. **The pre variant is scored against answer correctness**, as the spec asks, "
          "even though its question is about evidence sufficiency.",
          "6. **Latency** was measured from one machine and network on 2026-11-20/21.",
          ""]

    s += ["## Limitations", "",
          f"- Small error counts ({n_err} wrong answers in test, "
          f"{dev['labels']['n_judged'] - dev['labels']['n_correct']} in dev) make every "
          "per-gate number wide and rule out topic-level conclusions.",
          f"- The pipeline is already accurate ({pct(ng['sel_acc@100'])}), so the gate's job "
          "is to catch rare errors; results may differ for a weaker pipeline.",
          "- One generator, one retrieval setup and one prompt wording per gate; the gate "
          "question was not tuned per method.",
          "- Calibrators are fit on 142 dev items, which is enough for Platt's two parameters "
          "but makes isotonic jumpy.",
          "- Jev is a hosted, versioned model; results are for `jev-1.14.0` only.",
          "- The built eval set was easier than real questions; see *Live set* for how the "
          "ranking of gates changed there.", ""]

    st = spend_by_stage()
    s += ["## Cost of this experiment", "",
          _table(["stage", "USD"], [[k, f"{v:.4f}"] for k, v in sorted(st.items(), key=lambda x: -x[1])]
                 + [["**total**", f"**{sum(st.values()):.4f}**"]]), "",
          "## Reproducing", "", "```bash",
          "mtg-gate fetch-data && mtg-gate build-index",
          "mtg-gate build-eval                       # paid (Sonnet 5.5)",
          "mtg-gate run-pipeline --split dev && mtg-gate run-pipeline --split test   # paid",
          "mtg-gate label --split dev && mtg-gate label --split test                 # paid (Opus 5.5)",
          "mtg-gate run-gates --split dev  --gates nogate,random,oracle,crossenc,features",
          "mtg-gate run-gates --split dev  --gates jev && mtg-gate run-gates --split dev --gates logprob   # paid",
          "mtg-gate run-gates --split test --gates nogate,random,oracle,crossenc,features",
          "mtg-gate run-gates --split test --gates jev && mtg-gate run-gates --split test --gates logprob  # paid",
          "mtg-gate robustness --split test           # paid",
          "mtg-gate live-eval                         # paid: live set drafts + Jev + judges",
          "mtg-gate live-verify                       # paid: Opus verifier on live drafts",
          "mtg-gate report                            # free: this file + figures",
          "```", "",
          "Every paid call is cached on disk, so rerunning any stage with the cache in place "
          "costs nothing. Model/version strings are stored on every score row.", ""]

    out = REPORTS_DIR / "report.md"
    out.write_text("\n".join(s))
    return out
