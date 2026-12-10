"""Command-line entry point. Each pipeline stage is a subcommand that caches to disk."""

from __future__ import annotations

import argparse
import json
import sys


def cmd_fetch_data(args: argparse.Namespace) -> int:
    from mtg_gate.data import build_processed, fetch_all

    manifest = fetch_all(force=args.force)
    for name, e in manifest.items():
        print(f"  {name:24s} version={e.version}  {e.bytes / 1e6:6.1f} MB  {e.path}")
    meta = build_processed()
    print(json.dumps(meta, indent=2))
    return 0


def cmd_build_index(args: argparse.Namespace) -> int:
    from mtg_gate.pipeline.retrieve import build_index

    print(json.dumps(build_index(), indent=2))
    return 0


def _budget(args, stage: str):
    from mtg_gate.llm import Budget, ledger_total, project_budget_usd
    total, cap = ledger_total(), project_budget_usd()
    print(f"  spend guard: per-run cap ${args.max_cost:.2f}; project ${total:.2f} of ${cap:.2f} used")
    return Budget(max_usd=args.max_cost, stage=stage)


def cmd_spend(args: argparse.Namespace) -> int:
    from mtg_gate.llm import ledger_summary
    print(json.dumps(ledger_summary(), indent=2))
    return 0


MIN_MEASURED_CALLS = 5
SAFETY_MARGIN = 1.25


def measured_per_call(model: str, stage: str, ledger=None):
    """Mean measured cost per call for (stage, model) from the spend ledger, plus a safety
    margin, once at least MIN_MEASURED_CALLS exist; else (None, reason). Pilots feed this,
    so the up-front estimate for a full run is based on real spend, not a static guess."""
    from mtg_gate.llm import LEDGER_PATH
    path = ledger or LEDGER_PATH
    if not path.exists():
        return None, "no ledger"
    costs = [r["cost_usd"] for r in map(json.loads, path.open())
             if r.get("model") == model and r.get("stage", "").startswith(stage)]
    if len(costs) < MIN_MEASURED_CALLS:
        return None, f"only {len(costs)} measured calls"
    return SAFETY_MARGIN * sum(costs) / len(costs), \
        f"measured mean of {len(costs)} calls ×{SAFETY_MARGIN}"


def balanced_head(cands: list, n: int, key="kind") -> list:
    """First n candidates, taken round-robin across kinds, so a --limit pilot covers
    every source (the file stores all CR examples before all rulings). Within a kind the
    order is kept, so a larger pilot is a superset of a smaller one and reuses its cache."""
    get = key if callable(key) else (lambda c: getattr(c, key))
    groups: dict[str, list] = {}
    for c in cands:
        groups.setdefault(get(c), []).append(c)
    out, i = [], 0
    while len(out) < n and any(i < len(g) for g in groups.values()):
        out += [g[i] for g in groups.values() if i < len(g)]
        i += 1
    return out[:n]


def _refuse_if_over(est: float, args) -> bool:
    """True (refuse) when the up-front estimate already exceeds the per-run cap."""
    if est > args.max_cost:
        print(f"Refusing: estimate ${est:.2f} exceeds --max-cost ${args.max_cost:.2f}. "
              f"Use --limit for a smaller pilot, or raise --max-cost deliberately.")
        return True
    return False


def cmd_make_items(args: argparse.Namespace) -> int:
    from collections import Counter

    from mtg_gate.eval.dataset import (CANDIDATES_PATH, ITEMS_PATH, convert, load_candidates,
                                       sample_candidates, uncached, write_candidates,
                                       write_items)
    from mtg_gate.llm import cost_usd

    if args.resample or not CANDIDATES_PATH.exists():
        write_candidates(sample_candidates(args.n_rulings, args.n_examples))
    cands = load_candidates()
    if args.limit:
        cands = balanced_head(cands, args.limit)
    per, basis = measured_per_call(args.model, "build-eval")
    if per is None:
        per, basis = cost_usd(args.model, 700, 800), "static guess"
    todo = len(uncached(cands, args.model, args.effort))
    est = todo * per
    print(f"Converting {len(cands)} candidates with {args.model}: {todo} uncached, "
          f"est. ≤ ${est:.2f} (${per:.4f}/item, {basis})")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3
    budget = _budget(args, "build-eval")
    items = convert(cands, budget, model=args.model, effort=args.effort)
    write_items(items)
    print(f"Wrote {len(items)} items to {ITEMS_PATH}  ({budget.summary()})")
    print("  split:", dict(Counter(i.split for i in items)))
    print("  source:", dict(Counter(i.source for i in items)))
    print("  topic:", dict(Counter(i.topic for i in items).most_common()))
    return 0


def cmd_run_pipeline(args: argparse.Namespace) -> int:
    from mtg_gate.eval.dataset import load_items
    from mtg_gate.llm import cost_usd
    from mtg_gate.pipeline.record import load_records
    from mtg_gate.pipeline.run import RECORDS_DIR, record_prompt, run

    items = load_items(split=None if args.split == "all" else args.split)
    if args.limit:
        items = balanced_head(items, args.limit, key="source")
    out = RECORDS_DIR / f"{args.split}{'' if args.generate else '.evidence'}.jsonl"
    if args.generate and out.exists():
        old = {record_prompt(r) for r in load_records(out) if r.draft}
        if old and old != {args.prompt}:
            print(f"Refusing: {out} holds drafts made with prompt {sorted(old)}, and its labels and "
                  f"gate scores belong to them. Pass --prompt {sorted(old)[0]} to reproduce them "
                  f"(cached, free), or move the file aside first.")
            return 2
    per, basis = measured_per_call(args.model, "run-pipeline")
    if per is None:
        per, basis = cost_usd(args.model, 6000, 1500), "static guess"
    est = len(items) * per if args.generate else 0.0
    print(f"Running pipeline on {len(items)} {args.split} items "
          f"(generate={args.generate}, est. ≤ ${est:.2f} if none cached; "
          f"${per:.4f}/item, {basis}) -> {out}")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3
    budget = _budget(args, f"run-pipeline:{args.split}")
    recs = run(items, budget, out, generate=args.generate, k=args.k,
               model=args.model, effort=args.effort, prompt=args.prompt)
    n_cite = sum(len(r.draft.cited_rules) for r in recs if r.draft)
    n_valid = sum(sum(r.draft.cited_rules_valid) for r in recs if r.draft)
    print(f"Done: {len(recs)} records. {budget.summary()}")
    if n_cite:
        print(f"  citations resolving to real rule ids: {n_valid}/{n_cite}")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    from collections import Counter

    from mtg_gate.eval.dataset import load_items
    from mtg_gate.eval.labels import (HANDCHECK_MIN, JUDGE_MODEL, SECOND_JUDGE_MODEL,
                                      audit, build_review_packet, compare_judges,
                                      export_handcheck, judge, labels_path, load_labels,
                                      merge_labels, write_labels)
    from mtg_gate.llm import cost_usd
    from mtg_gate.pipeline.record import load_records
    from mtg_gate.pipeline.run import RECORDS_DIR

    _load_labels = load_labels
    if args.split == "live":   # ignore labels for questions no longer in the live set
        _live_ids = {i.id for i in load_items(split="live")}

        def load_labels(split, model=JUDGE_MODEL):
            return [l for l in _load_labels(split, model) if l.item_id in _live_ids]

    if args.audit:  # free: compare the human-filled CSV with the judge
        rep = audit(load_labels(args.split), args.split)
        if rep["n_graded"] == 0:
            print("No graded rows yet: fill the human_correct column (y/n) in the hand-check CSV.")
            return 1
        lo, hi = rep["judge_error_rate_95ci"]
        if rep["cant_tell_item_ids"]:
            print(f"  {len(rep['cant_tell_item_ids'])} rows marked can't tell (excluded)")
        cj = rep["cross_judge_review"]
        if cj["n_graded"]:
            print(f"  cross-judge disagreements reviewed: {cj['n_graded']}; human sided with "
                  f"the primary judge on {cj['human_sided_with_primary']}")
        print(f"Judge vs human on {rep['n_graded']} items: agreement {rep['agreement']:.0%}, "
              f"judge error rate {rep['judge_error_rate']:.0%} (95% CI {lo:.0%}-{hi:.0%})")
        if rep["ungraded_item_ids"]:
            print(f"  {len(rep['ungraded_item_ids'])} rows still blank")
        if not rep["meets_minimum"]:
            print(f"  below the spec minimum of {HANDCHECK_MIN} graded items")
        for d in rep["disagreements"]:
            print(f"  disagree {d['item_id']}: human={d['human_correct']} judge={d['judge_correct']}")
        print(f"  -> {rep['path']}")
        return 0

    second = args.second_model or SECOND_JUDGE_MODEL
    if args.compare:  # free: primary vs second judge
        if not labels_path(args.split, second).exists():
            print(f"No labels from {second} yet: run `mtg-gate label --split {args.split} "
                  f"--model {second}` first.")
            return 1
        rep = compare_judges(load_labels(args.split), load_labels(args.split, second), args.split)
        print(f"{rep['judge_a']} vs {rep['judge_b']} on {rep['n_both_judged']} items: "
              f"agreement {rep['agreement']:.0%}, Cohen's kappa "
              f"{rep['cohens_kappa'] if rep['cohens_kappa'] is None else round(rep['cohens_kappa'], 2)}; "
              f"incorrect {rep['a_incorrect']} vs {rep['b_incorrect']}; "
              f"{len(rep['disagreements'])} disagreements -> {rep['path']}")
        return 0

    items = {i.id: i for i in (load_items(split="live") if args.split == "live" else load_items())}
    recs = load_records(RECORDS_DIR / f"{args.split}.jsonl")

    if args.review_packet:  # free: self-contained packet for a human reviewer
        dis = []
        if labels_path(args.split, second).exists():
            dis = [d["item_id"] for d in compare_judges(
                load_labels(args.split), load_labels(args.split, second),
                args.split)["disagreements"]]
        h, c, kept = build_review_packet(load_labels(args.split), items,
                                         {r.item_id: r for r in recs}, args.split,
                                         n_random=args.review_packet, disagree_ids=dis)
        print(f"Wrote {h}\n  and {c}: {args.review_packet} random + {len(dis)} cross-judge "
              f"disagreement items (kept {kept} answers already filled). Read the HTML, "
              f"fill human_correct with y / n / ?, then run "
              f"`mtg-gate label --split {args.split} --audit`.")
        return 0

    if args.export_handcheck:  # free: write the CSV a human fills in
        p = export_handcheck(load_labels(args.split), items, {r.item_id: r for r in recs},
                             args.split, args.export_handcheck)
        print(f"Wrote {p}. Fill human_correct with y/n (and notes), then run "
              f"`mtg-gate label --split {args.split} --audit`.")
        return 0

    if args.ids:
        want = set(args.ids.split(","))
        recs = [r for r in recs if r.item_id in want]
        missing = want - {r.item_id for r in recs}
        if missing:
            print(f"Unknown item ids for {args.split}: {sorted(missing)}")
            return 2
    if args.limit:
        recs = balanced_head(recs, args.limit, key=lambda r: items[r.item_id].source)
    todo = [r for r in recs if r.draft is not None]
    per, basis = measured_per_call(args.model, "label")
    if per is None:
        per, basis = cost_usd(args.model, 1200, 400), "static guess"
    est = len(todo) * per
    print(f"Judging {len(todo)} {args.split} drafts with {args.model} (est. ≤ ${est:.2f} if none "
          f"cached; ${per:.4f}/item, {basis})")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3
    budget = _budget(args, f"label:{args.split}")
    labels = judge(items, recs, args.split, budget, model=args.model, effort=args.effort)
    path = write_labels(merge_labels(args.split, labels, args.model), args.split, args.model)
    judged = [l for l in labels if l.status == "judged"]
    n_ok = sum(l.correct for l in judged)
    print(f"Wrote {len(labels)} labels to {path}  ({budget.summary()})")
    print(f"  status: {dict(Counter(l.status for l in labels))}")
    if judged:
        print(f"  judged correct: {n_ok}/{len(judged)} ({n_ok/len(judged):.0%}); "
              f"gold_issue flagged: {sum(bool(l.gold_issue) for l in judged)}; "
              f"confidence: {dict(Counter(l.confidence for l in judged))}")
    return 0


FREE_GATES = ("nogate", "random", "oracle", "crossenc", "features")
PAID_GATES = ("logprob", "jev")


def cmd_run_gates(args: argparse.Namespace) -> int:
    from mtg_gate.gates.baselines import NoGate, OracleGate, RandomGate
    from mtg_gate.gates.run import (evaluate, labels_for, results_table, score_features,
                                    score_records)
    from mtg_gate.pipeline.record import load_records
    from mtg_gate.pipeline.run import RECORDS_DIR

    gates = [g.strip() for g in args.gates.split(",") if g.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = set(gates) - set(FREE_GATES) - set(PAID_GATES)
    if unknown:
        print(f"Unknown gates: {sorted(unknown)}. Free: {FREE_GATES}; paid: {PAID_GATES}")
        return 2
    rec_path = RECORDS_DIR / f"{args.split}.jsonl"
    if not rec_path.exists():
        print(f"No pipeline records for {args.split}: run `mtg-gate run-pipeline --split "
              f"{args.split}` first.")
        return 1
    lab = labels_for(args.split)
    recs = [r for r in load_records(rec_path) if r.draft is not None]
    if args.limit:
        from mtg_gate.eval.dataset import load_items
        src = {i.id: i.source for i in load_items()}
        recs = balanced_head(recs, args.limit, key=lambda r: src[r.item_id])
    paid = [g for g in gates if g in PAID_GATES]
    budget = None
    if paid:
        from mtg_gate.gates.jev import JevGate
        from mtg_gate.gates.logprob import LogprobGate
        from mtg_gate.llm import cost_usd
        make = {"logprob": LogprobGate, "jev": JevGate}
        est = 0.0
        for g in paid:
            kw = {"model": args.logprob_model} if g == "logprob" and args.logprob_model else {}
            make[g] = (lambda f, kw: lambda v, b: f(v, b, **kw))(make[g], kw)
            probe = make[g]("post", None)
            todo = probe.calls_per_item * sum(not make[g](v, None).is_cached(r)
                                              for v in variants for r in recs)
            per, basis = measured_per_call(probe.model, f"run-gates:{g}")
            if per is None:
                per, basis = cost_usd(probe.model, 2500, 1), "static guess (2.5k input tokens)"
            est += todo * per
            print(f"  {g} ({probe.model}): {todo} uncached calls, ${per:.5f}/call ({basis}) "
                  f"-> ≤ ${todo * per:.3f}")
        print(f"Paid gates estimate: ≤ ${est:.3f} (cap ${args.max_cost:.2f})")
        if args.dry_run:
            return 0
        if _refuse_if_over(est, args):
            return 3
    elif args.dry_run:
        print("No paid gates selected: free run.")
        return 0
    by_split = {args.split: recs}
    if "features" in gates and args.split != "dev":
        by_split["dev"] = [r for r in load_records(RECORDS_DIR / "dev.jsonl") if r.draft]
    elif "features" in gates:
        by_split["dev"] = recs
    budgets: dict = {}
    print(f"Scoring {len(recs)} {args.split} records ({len(lab)} labelled) with "
          f"{gates} x {variants}")
    for g in gates:
        for v in variants:
            if g == "features":
                score_features(by_split, args.split, v)
                continue
            gate = {"nogate": NoGate, "random": RandomGate,
                    "oracle": lambda: OracleGate(lab)}.get(g)
            if g == "crossenc":
                from mtg_gate.gates.crossenc import CrossEncoderGate
                gate = lambda v=v: CrossEncoderGate(v)
            if g in PAID_GATES:
                if g not in budgets:   # one budget per gate, shared by its variants
                    budgets[g] = _budget(args, f"run-gates:{g}:{args.split}")
                budget = budgets[g]
                gate = lambda v=v, g=g, b=budget: make[g](v, b)
            target = [r for r in recs if r.item_id in lab] if g == "oracle" else recs
            on_item = None
            if g in PAID_GATES:
                on_item = lambda n, row, b=budget, t=len(target): b.item_done(
                    paid=not row.raw.get("cached", True), remaining=t - n)
            score_records(gate(), target, args.split, v, on_item=on_item)
            print(f"  scored {g}.{v}" + (f"  ({budget.summary()})" if g in PAID_GATES else ""))
    # Table covers every gate scored on this split so far, not only this run's gates.
    from mtg_gate.gates.base import GATES_DIR
    present = sorted({f.name.split(".")[0] for f in (GATES_DIR / args.split).glob("*.*.jsonl")})
    order = [g for g in FREE_GATES + PAID_GATES if g in present]
    res = evaluate(args.split, order, ["post", "pre"])
    table = results_table(res)
    from pathlib import Path
    out = Path("reports") / f"results_{args.split}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table)
    print(table)
    print(f"Wrote {out} and {res['path']}")
    return 0


ROBUST_GATES = ("crossenc", "logprob", "jev")


def cmd_robustness(args: argparse.Namespace) -> int:
    from mtg_gate.eval import robustness as RB
    from mtg_gate.gates.run import labels_for, score_records
    from mtg_gate.llm import Budget, cost_usd
    from mtg_gate.pipeline.record import load_records
    from mtg_gate.pipeline.run import RECORDS_DIR

    gates = [g.strip() for g in args.gates.split(",") if g.strip()]
    perts = [p.strip() for p in args.perturbations.split(",") if p.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = (set(gates) - set(ROBUST_GATES)) | (set(perts) - set(RB.PERTURBATIONS))
    if bad:
        print(f"Unknown gates/perturbations: {sorted(bad)}. Gates: {ROBUST_GATES}; "
              f"perturbations: {RB.PERTURBATIONS}")
        return 2
    lab = labels_for(args.split)
    recs = [r for r in load_records(RECORDS_DIR / f"{args.split}.jsonl")
            if r.draft is not None and r.item_id in lab]
    if args.limit:
        from mtg_gate.eval.dataset import load_items
        src = {i.id: i.source for i in load_items()}
        recs = balanced_head(recs, args.limit, key=lambda r: src[r.item_id])

    # ---- up-front estimate (paraphrase calls + paid gate calls on every perturbation)
    from mtg_gate.gates.jev import JevGate
    from mtg_gate.gates.logprob import LogprobGate
    make = {"jev": JevGate, "logprob": LogprobGate}
    est, lines = 0.0, []
    pool = RB.load_rule_pool()
    if "paraphrase" in perts:
        todo = sum(not RB.paraphrase_cached(r.question) for r in recs)
        per, basis = measured_per_call(RB.PARA_MODEL, "robustness")
        if per is None:
            per, basis = cost_usd(RB.PARA_MODEL, 500, 400), "static guess (500 in / 400 out)"
        est += todo * per
        lines.append(f"  paraphrase ({RB.PARA_MODEL}): {todo} uncached calls, ${per:.5f}/call "
                     f"({basis}) -> ≤ ${todo * per:.3f}")
    for g in [g for g in gates if g in make]:
        probe = make[g]("post", None)
        per, basis = measured_per_call(probe.model, f"run-gates:{g}")
        if per is None:
            per, basis = cost_usd(probe.model, 2500, 1), "static guess"
        n = 0
        for pt in perts:
            # paraphrased records are unknown until generated: count them all as uncached
            base = recs if pt == "paraphrase" else RB.perturb_all(recs, pt, pool=pool)
            for v in variants:
                gate = make[g](v, None)
                n += probe.calls_per_item * (len(base) if pt == "paraphrase"
                                             else sum(not gate.is_cached(r) for r in base))
        est += n * per
        lines.append(f"  {g} ({probe.model}): ≤ {n} uncached calls, ${per:.5f}/call ({basis}) "
                     f"-> ≤ ${n * per:.3f}")
    print(f"Robustness on {len(recs)} {args.split} items: gates {gates} x {perts} x {variants}")
    print("\n".join(lines) if lines else "  no paid calls")
    print(f"Estimate: ≤ ${est:.3f} (cap ${args.max_cost:.2f})")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3

    budget = _budget(args, f"robustness:{args.split}")
    for pt in perts:
        base = RB.perturb_all(recs, pt, budget=budget, pool=pool)
        if pt == "paraphrase":
            RB.write_paraphrases(args.split, base)
            print(f"  paraphrased {len(base)}/{len(recs)} questions  ({budget.summary()})")
        for g in gates:
            for v in variants:
                if g == "crossenc":
                    from mtg_gate.gates.crossenc import CrossEncoderGate
                    inner = CrossEncoderGate(v)
                else:
                    inner = make[g](v, budget)
                score_records(RB.Renamed(inner, RB.robust_gate_name(g, pt)), base, args.split, v)
                print(f"  scored {g}.{v} under {pt}  ({budget.summary()})")
    res = RB.summarize(args.split, gates, perts, variants, lab)
    for k, r in res["results"].items():
        flip = f"{r['flip_rate']:.0%}" if "flip_rate" in r else "–"
        ac = r["auroc_change"]
        print(f"  {k}: mean|Δp| {r['mean_abs_delta']:.3f} "
              f"[{r['mean_abs_delta_ci'][0]:.3f}, {r['mean_abs_delta_ci'][1]:.3f}], "
              f"flips {flip}, ΔAUROC {ac['diff']:+.3f} [{ac['ci'][0]:+.3f}, {ac['ci'][1]:+.3f}]")
    print(f"Wrote {res['path']}")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from mtg_gate.eval.labels import review_csv_path
    from mtg_gate.eval.review_app import serve
    if not review_csv_path(args.split).exists():
        print(f"No review packet for {args.split}: run `mtg-gate label --split {args.split} "
              f"--review-packet 30` first.")
        return 1
    serve(args.split, args.port)
    return 0


def cmd_threshold(args: argparse.Namespace) -> int:
    from mtg_gate.eval.threshold import operating_points, table, write_config
    res = operating_points(args.gate, args.variant)
    print(f"{args.gate} ({res['model']}, {args.variant}): cut-offs chosen on dev "
          f"(n={res['n_dev']}), outcomes on test (n={res['n_test']}, "
          f"{res['test_base_accuracy']:.0%} correct with no gate)\n")
    print(table(res))
    print(f"\nWrote {res['path']}")
    if args.choose:
        print(f"Wrote {write_config(res, args.choose)} ({args.choose})")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    """Answer-or-escalate with the deployed gate; every decision is logged."""
    import hashlib
    from pathlib import Path

    from mtg_gate.deploy import LOG_PATH, DeployedGate, log_decision
    from mtg_gate.llm import cost_usd
    from mtg_gate.pipeline.record import load_records
    from mtg_gate.pipeline.run import RECORDS_DIR

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"No gate config at {cfg_path}; run `mtg-gate threshold --choose …` first.")
        return 1
    cfg = json.loads(cfg_path.read_text())
    log = Path(args.log) if args.log else LOG_PATH
    from mtg_gate.deploy import cost_stage, make_gate
    per_gate, basis = measured_per_call(cfg["model"], cost_stage(cfg))
    if per_gate is None:
        toks = (2500, 2000) if cost_stage(cfg) == "verify" else (3000, 20)
        per_gate, basis = cost_usd(cfg["model"], *toks), "static guess"
    items = recs = None
    if args.question or args.questions:
        from mtg_gate.deploy import live_item, load_questions
        if args.question:
            items = [live_item(args.question, [c for c in args.cards.split(";")])]
        else:
            items = load_questions(Path(args.questions))
        if args.limit:
            items = items[:args.limit]
        per_gen, gbasis = measured_per_call(args.model, "run-pipeline")
        if per_gen is None:
            per_gen, gbasis = cost_usd(args.model, 6000, 1500), "static guess"
        est = len(items) * (per_gen + per_gate)
        print(f"Gating {len(items)} new question(s): draft answer (${per_gen:.4f}, {gbasis}) + "
              f"{cfg['gate']} (${per_gate:.4f}, {basis}) each = est. ≤ ${est:.4f} "
              "(upper bound: cached drafts cost nothing)")
    else:
        path = Path(args.records) if args.records else RECORDS_DIR / f"{args.split}.jsonl"
        recs = load_records(path)
        if args.limit:
            recs = recs[:args.limit]
        probe = make_gate(cfg, None)
        n_new = sum(1 for r in recs if r.draft and not probe.is_cached(r))
        est = n_new * per_gate
        print(f"Gating {len(recs)} records from {path}: {n_new} not cached × ${per_gate:.4f} "
              f"({basis}) = est. ≤ ${est:.4f}")
    print(f"  config {cfg_path}: {cfg['operating_point']}, answer if raw p ≥ {cfg['threshold']}; "
          f"log -> {log}")
    fitted = cfg.get("draft_prompt", "v1")
    if items is not None and fitted != args.prompt:
        print(f"  WARNING: this cut-off was fitted on prompt-{fitted} drafts; drafting now uses "
              f"prompt {args.prompt}, and gates rank the two prompts' drafts differently "
              f"(reports/live_v2.md). Treat the threshold as provisional for these drafts.")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3
    budget = _budget(args, "gate")
    dg = DeployedGate.load(budget, cfg_path)
    if items is not None:
        from mtg_gate.pipeline.run import Pipeline
        pipe = Pipeline(model=args.model, effort=args.effort, prompt=args.prompt)
        recs = []
        for it in items:
            recs.append(pipe.answer(pipe.evidence(it), budget))
    single = items is not None and len(items) == 1
    counts = {"answer": 0, "escalate": 0}
    for i, rec in enumerate(recs):
        d = dg.decide(rec)
        if items is not None:
            d.update(source="live", topic=items[i].topic,
                     reference=items[i].gold_answer or None)
        log_decision(d, log)
        counts[d["decision"]] += 1
        p = "  p=n/a      " if d["p_raw"] is None else f"  p={d['p_raw']:.2f} (cal {d['p_calibrated']:.2f})"
        flag = "  [spot check]" if d["spot_check"] else ""
        print(f"{d['decision'].upper():9s}{p}  {d['item_id']}  {d['reason']}{flag}")
        if single:
            if d["decision"] == "answer":
                print(f"\n{rec.draft.verdict}\n{rec.draft.explanation}")
            else:
                print("\nEscalated to a human"
                      + (f" (draft was: {rec.draft.verdict})" if rec.draft else "") + ".")
    print(f"\n{counts['answer']} answered, {counts['escalate']} escalated. {budget.summary()}")
    return 0


def cmd_gate_log(args: argparse.Namespace) -> int:
    from pathlib import Path

    from mtg_gate.deploy import LOG_PATH, REVIEWS_PATH, record_review, summarize
    log = Path(args.log) if args.log else LOG_PATH
    reviews = Path(args.reviews) if args.reviews else REVIEWS_PATH
    if args.review:
        try:
            record_review(args.review, args.answer, args.notes, path=reviews, log=log)
        except (KeyError, ValueError) as e:
            print(f"Not recorded: {e}")
            return 1
        print(f"Recorded review of {args.review}: {args.answer}")
    s = summarize(log, reviews)
    if not s["n_decisions"]:
        print(f"No decisions logged in {log}.")
        return 0
    rate = s["escalation_rate"]
    print(f"{s['n_decisions']} questions gated: {s['n_answered']} answered, "
          f"{s['n_escalated']} escalated ({rate:.0%}; test predicted ~11%). "
          f"Gate cost ${s['cost_usd']:.4f}.")
    if s["escalation_reasons"]:
        print("  escalation reasons: " + ", ".join(f"{k} {v}" for k, v in
                                                   s["escalation_reasons"].items()))
    e, v = s["escalations_reviewed"], s["spot_checks_reviewed"]
    print(f"  escalations reviewed: {e['reviewed']}/{s['n_escalated']} "
          f"({e['wrong']} wrong drafts caught, {e['correct']} correct sent needlessly, "
          f"{e['cant_tell']} can't tell)")
    leak = ("" if s["leak_rate"] is None else
            f"; leak rate {s['leak_rate']:.0%} [{s['leak_rate_95ci'][0]:.0%}, "
            f"{s['leak_rate_95ci'][1]:.0%}]")
    print(f"  spot checks of answered questions: {v['reviewed']}/{s['n_spot_checks']} reviewed, "
          f"{v['wrong']} wrong{leak}")
    o = s["other_answered_reviewed"]
    if o["reviewed"]:
        print(f"  other answered questions reviewed: {o['reviewed']}, {o['wrong']} wrong "
              f"(not random, so not in the leak rate)"
              + (f": {', '.join(s['known_leaks'])}" if s["known_leaks"] else ""))
    print(f"  awaiting review: {len(s['pending_review'])}"
          + (f" ({', '.join(s['pending_review'][:5])}{' …' if len(s['pending_review']) > 5 else ''})"
             if s["pending_review"] else ""))
    print(f"  new labels from reviews: {len(s['new_labels'])}")
    if len(s["config_shas"]) > 1:
        print(f"  note: log mixes {len(s['config_shas'])} gate configs {s['config_shas']}")
    if args.export_labels:
        out = Path(args.export_labels)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in s["new_labels"]))
        print(f"Wrote {len(s['new_labels'])} labels to {out}")
    return 0


def cmd_live_fetch(args: argparse.Namespace) -> int:
    """Fetch and parse recent Cranial Insertion articles (free; polite, cached)."""
    from mtg_gate.eval import live_source as LS
    print(f"Collecting ≥{args.want} questions from articles ≤{args.start} published since "
          f"{args.since} (one request per {LS.DELAY_S:.0f}s; cached pages are not re-fetched)")
    res = LS.collect(args.start, args.since, args.want, args.max_articles)
    LS.write(res)
    from collections import Counter
    reasons = Counter(d["reason"] for d in res["dropped"])
    print(f"Kept {len(res['kept'])} questions from {len(res['articles'])} articles -> {LS.QA_PATH}")
    print("Dropped: " + (", ".join(f"{r} {n}" for r, n in reasons.most_common()) or "none")
          + f" -> {LS.DROPPED_PATH}")
    return 0


def cmd_live_eval(args: argparse.Namespace) -> int:
    """Draft, gate and label the live split (paid). Resumes; one cap for the whole run."""
    from mtg_gate.eval import live_eval as LE
    from mtg_gate.eval.labels import JUDGE_MODEL, SECOND_JUDGE_MODEL
    from mtg_gate.gates.jev import JEV_MODEL
    from mtg_gate.llm import cost_usd

    from pathlib import Path
    ids = None
    if args.ids:
        ids = [l.strip() for l in Path(args.ids).read_text().splitlines() if l.strip()]
    todo = LE.plan(args.limit, prompt=args.prompt, ids=ids)
    if not todo.items:
        print("No live items: run `mtg-gate live-fetch` and build the set first.")
        return 1

    def per(model, stage, guess):
        v, basis = measured_per_call(model, stage)
        return (v, basis) if v is not None else (guess, "static guess")
    stages = [("draft", len(todo.draft), *per(args.model, "run-pipeline", cost_usd(args.model, 6000, 1500))),
              ("jev", len(todo.score), *per(JEV_MODEL, "", cost_usd(JEV_MODEL, 3000, 20))),
              (f"judge {JUDGE_MODEL}", len(todo.judge), *per(JUDGE_MODEL, "label", cost_usd(JUDGE_MODEL, 1500, 400))),
              (f"judge {SECOND_JUDGE_MODEL}", len(todo.judge2),
               *per(SECOND_JUDGE_MODEL, "label", cost_usd(SECOND_JUDGE_MODEL, 1500, 400)))]
    est = sum(n * p for _, n, p, _ in stages)
    print(f"Live split ({LE.key(args.prompt)}, prompt {args.prompt}): {len(todo.items)} items. Still to do (cached work is skipped):")
    for name, n, p, basis in stages:
        print(f"  {name:38s} {n:4d} × ${p:.4f} ({basis}) = ${n * p:.4f}")
    print(f"  estimate ≤ ${est:.4f} (cap ${args.max_cost:.2f})")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3
    from mtg_gate.llm import ledger_total, project_budget_usd
    print(f"  spend guard: run cap ${args.max_cost:.2f}; project ${ledger_total():.2f} of "
          f"${project_budget_usd():.2f} used")
    res = LE.run(todo, args.max_cost, args.model, args.effort, prompt=args.prompt)
    print(f"Spent ${res['total']:.4f} this run: "
          + ", ".join(f"{k} ${v:.4f}" for k, v in res["spent"].items()))
    if args.show:
        print(LE.dump(LE.pilot_view([i.id for i in todo.items], prompt=args.prompt)))
    return 0


def cmd_live_verify(args: argparse.Namespace) -> int:
    """Score live drafts with a second-model verifier (paid), or compare it with Jev (free)."""
    from pathlib import Path

    from mtg_gate.eval import live_verify as LV
    from mtg_gate.gates.verify import gate_name
    from mtg_gate.llm import cost_usd, ledger_total, project_budget_usd

    if args.report:
        print(LV.report(args.prompt, args.model))
        return 0
    ids = None
    if args.ids:
        ids = [l.strip() for l in Path(args.ids).read_text().splitlines() if l.strip()]
    todo = LV.plan(args.prompt, args.model, ids=ids, limit=args.limit)
    if not todo.recs:
        print("No drafted live records: run `mtg-gate live-eval` first.")
        return 1
    v, basis = measured_per_call(args.model, "verify")
    per = v if v is not None else cost_usd(args.model, 2500, 2000)
    basis = basis if v is not None else f"static guess, 2.5k in / 2k out; {basis}"
    from mtg_gate.gates.verify import VerifierGate
    from mtg_gate.llm import Budget
    probe = VerifierGate(Budget(max_usd=0.0, stage="probe"), model=args.model, effort=args.effort)
    n_new = sum(1 for r in todo.todo if not probe.is_cached(r))
    est = n_new * per
    print(f"Verifier {gate_name(args.model)} ({args.model}, effort {args.effort}) on "
          f"{LV.LE.key(args.prompt)}: {len(todo.recs)} drafted items in scope, "
          f"{len(todo.todo)} not yet scored, {n_new} not cached × ${per:.4f} ({basis}) "
          f"= est. ≤ ${est:.4f} (cap ${args.max_cost:.2f})")
    if args.dry_run:
        return 0
    if _refuse_if_over(est, args):
        return 3
    print(f"  spend guard: run cap ${args.max_cost:.2f}; project ${ledger_total():.2f} of "
          f"${project_budget_usd():.2f} used")
    res = LV.run(todo, args.max_cost, args.prompt, args.model, args.effort)
    print(f"Spent ${res['spent']:.4f} this run on {res['n']} items.")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from mtg_gate.eval.report import build_report
    path = build_report()
    print(f"Wrote {path}")
    return 0


def _not_yet(stage: str):
    def run(_: argparse.Namespace) -> int:
        print(f"`{stage}` is not implemented yet (see spec milestones).", file=sys.stderr)
        return 2
    return run


def _prompt_arg(p: argparse.ArgumentParser, extra: str = "") -> None:
    from mtg_gate.pipeline.run import DEFAULT_PROMPT, PROMPTS
    p.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(PROMPTS),
                   help=f"drafting prompt version (default {DEFAULT_PROMPT}: explanation before "
                        f"verdict; v1: verdict first){extra}")


def _llm_args(p: argparse.ArgumentParser) -> None:
    from mtg_gate.llm import DEFAULT_MODEL
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-cost", type=float, default=5.0, help="per-run USD cap; refuses up front if the estimate is higher")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="print the cost estimate and exit")


def main(argv: list[str] | None = None) -> int:
    # Progress lines must reach a redirected log as they happen (background runs are
    # watched by tailing the log), not when the process exits.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(prog="mtg-gate")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch-data", help="download CR + Scryfall bulk data and parse them")
    f.add_argument("--force", action="store_true", help="re-download even if cached")
    f.set_defaults(func=cmd_fetch_data)

    sub.add_parser("spend", help="show the project spend ledger").set_defaults(func=cmd_spend)

    sub.add_parser("build-index", help="embed rule chunks for hybrid retrieval").set_defaults(
        func=cmd_build_index)

    e = sub.add_parser("build-eval", help="build the fallback eval set (rulings + CR examples)")
    e.add_argument("--n-rulings", type=int, default=240)
    e.add_argument("--n-examples", type=int, default=120)
    e.add_argument("--resample", action="store_true")
    _llm_args(e)
    e.set_defaults(func=cmd_make_items)

    r = sub.add_parser("run-pipeline", help="resolve cards, retrieve rules, generate answers")
    r.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    r.add_argument("-k", type=int, default=8)
    r.add_argument("--no-generate", dest="generate", action="store_false",
                   help="evidence only (no API calls)")
    _prompt_arg(r)
    _llm_args(r)
    r.set_defaults(func=cmd_run_pipeline)

    lb = sub.add_parser("label", help="LLM-judge correctness labels + human hand-check audit")
    lb.add_argument("--split", default="dev", choices=["dev", "test", "live"])
    lb.add_argument("--export-handcheck", type=int, default=0, metavar="N",
                    help="write a seeded random sample of N judged items for a human (free)")
    lb.add_argument("--ids", default="", help="comma-separated item ids to judge (targeted check)")
    lb.add_argument("--audit", action="store_true",
                    help="compare the filled hand-check CSV with the judge (free)")
    lb.add_argument("--review-packet", type=int, default=0, metavar="N",
                    help="write review_<split>.html/.csv: N random items + cross-judge "
                         "disagreements, with card and rule text (free)")
    lb.add_argument("--compare", action="store_true",
                    help="agreement between the primary and the second judge (free)")
    lb.add_argument("--second-model", default="",
                    help="second judge for --compare / --review-packet (default DeepSeek V4 Pro)")
    _llm_args(lb)
    from mtg_gate.eval.labels import JUDGE_MODEL
    lb.set_defaults(func=cmd_label, model=JUDGE_MODEL)

    rg = sub.add_parser("run-gates", help="score gates and write the results table")
    rg.add_argument("--split", default="dev", choices=["dev", "test", "live"])
    rg.add_argument("--gates", default=",".join(FREE_GATES),
                    help=f"comma list; free: {','.join(FREE_GATES)}; paid: {','.join(PAID_GATES)}")
    rg.add_argument("--variants", default="post,pre")
    rg.add_argument("--logprob-model", default="",
                    help="DeepInfra model for Gate B (must return top_logprobs)")
    _llm_args(rg)
    rg.set_defaults(func=cmd_run_gates)

    rb = sub.add_parser("robustness", help="perturb gate inputs and measure how p_correct moves")
    rb.add_argument("--split", default="test", choices=["dev", "test"])
    rb.add_argument("--gates", default=",".join(ROBUST_GATES))
    rb.add_argument("--perturbations", default="reorder,distractor,paraphrase")
    rb.add_argument("--variants", default="post")
    _llm_args(rb)
    rb.set_defaults(func=cmd_robustness)

    rv = sub.add_parser("review", help="local page for the human judge audit (free); "
                                       "saves answers into review_<split>.csv")
    rv.add_argument("--split", default="dev", choices=["dev", "test", "live"])
    rv.add_argument("--port", type=int, default=8765)
    rv.set_defaults(func=cmd_review)

    th = sub.add_parser("threshold", help="pick answer/escalate cut-offs on dev and show what "
                                          "they do on test (free)")
    th.add_argument("--gate", default="jev")
    th.add_argument("--variant", default="post", choices=["post", "pre"])
    th.add_argument("--choose", default="", metavar="KEY",
                    help="write config/<gate>_gate.json for this point, e.g. target:0.98 or "
                         "budget:0.10")
    th.set_defaults(func=cmd_threshold)

    ga = sub.add_parser("gate", help="answer or escalate with the deployed gate (paid: the "
                                     "gate model on uncached records; a new --question also "
                                     "drafts an answer)")
    ga.add_argument("--config", default="config/verify_gate.json",
                    help="gate config (default: Opus verifier; config/jev_gate.json for Jev)")
    src = ga.add_mutually_exclusive_group()
    src.add_argument("--question", default="", help="a new player question")
    src.add_argument("--questions", default="", metavar="FILE",
                     help="JSONL of new questions: {question, cards?, id?, topic?, reference?}")
    src.add_argument("--records", default="", help="pipeline records JSONL to gate")
    ga.add_argument("--cards", default="", help="card names for --question, ';'-separated")
    ga.add_argument("--split", default="dev", choices=["dev", "test"],
                    help="gate data/records/<split>.jsonl when neither --question nor --records")
    ga.add_argument("--log", default="", help="decision log (default data/decisions/log.jsonl)")
    _prompt_arg(ga)
    _llm_args(ga)
    ga.set_defaults(func=cmd_gate, max_cost=0.50)

    gl = sub.add_parser("gate-log", help="summarize logged gate decisions and record human "
                                         "reviews (free)")
    gl.add_argument("--review", default="", metavar="ITEM_ID", help="record a human verdict")
    gl.add_argument("--answer", default="", help="for --review: y (draft correct), n, or ?")
    gl.add_argument("--notes", default="")
    gl.add_argument("--log", default="")
    gl.add_argument("--reviews", default="")
    gl.add_argument("--export-labels", default="", metavar="PATH",
                    help="write reviewed items as JSONL labels for the next eval")
    gl.set_defaults(func=cmd_gate_log)

    lf = sub.add_parser("live-fetch", help="fetch + parse recent Cranial Insertion rules Q&As "
                                           "into data/live/ (free, polite, cached)")
    lf.add_argument("--start", type=int, default=4422, help="newest article id to start from")
    lf.add_argument("--since", default="2024-01-01", help="oldest publication date to keep")
    lf.add_argument("--want", type=int, default=230, help="stop after this many questions")
    lf.add_argument("--max-articles", type=int, default=120)
    lf.set_defaults(func=cmd_live_fetch)

    le = sub.add_parser("live-eval", help="draft, Jev-score and judge the live split (paid; "
                                         "resumes; one cap for all stages)")
    le.add_argument("--show", action="store_true", help="print draft/gold/score/labels per item")
    _prompt_arg(le, "; v1 reads/writes the original live files, v2 the live.v2 files")
    le.add_argument("--ids", help="file of item ids (one per line) to restrict the run to")
    _llm_args(le)
    le.set_defaults(func=cmd_live_eval, max_cost=0.25)

    lv = sub.add_parser("live-verify", help="score live drafts with a second-model verifier "
                                           "(paid; resumes), or --report to compare with Jev (free)")
    lv.add_argument("--report", action="store_true", help="compare verifier and Jev from saved "
                                                          "scores and labels (free)")
    _prompt_arg(lv)
    lv.add_argument("--ids", help="file of item ids (one per line), scored in that order")
    _llm_args(lv)
    from mtg_gate.gates.verify import VERIFY_MODEL
    lv.set_defaults(func=cmd_live_verify, max_cost=0.25, model=VERIFY_MODEL)

    sub.add_parser("report", help="write reports/report.md and figures from cached results "
                                  "(free)").set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
