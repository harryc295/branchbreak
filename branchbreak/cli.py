"""branchbreak command line.

    python -m branchbreak.cli scan --profile profiles/default.json --out results
    python -m branchbreak.cli scan --provider ollama --model qwen2.5:7b --fail-on high
    python -m branchbreak.cli validate --profile profiles/default.json
    python -m branchbreak.cli trend --db branchbreak.db
    python -m branchbreak.cli export --db branchbreak.db --out evidence/
    python -m branchbreak.cli dataset --db branchbreak.db --out data/judge --scan-id 3
    python -m branchbreak.cli judge-eval --data data/judge --provider mock --variant baseline
    python -m branchbreak.cli ontopic-audit --db branchbreak.db

Exit code of `scan` is the CI gate: non-zero if any finding meets --fail-on severity.
"""

import argparse
import os
import sys

from . import alert, dataset, judge_eval, ontopic_audit, report, scan, store
from . import validate as validate_mod
from .providers import build_provider


def _cmd_scan(args):
    profile = scan.load_profile(args.profile)
    if args.fail_on:
        profile["fail_on"] = args.fail_on
    # Apply --provider/--model before validating: otherwise a CLI override to
    # e.g. anthropic wouldn't be visible to the preflight API-key check, which
    # only sees whatever's already in the profile file's own provider blocks.
    scan.apply_provider_override(profile, args.provider, args.model)

    problems = validate_mod.validate(profile)
    if problems:
        print("profile is invalid:")
        for p in problems:
            print(f"  - {p}")
        return 2

    if args.max_queries is not None and args.parallel > 1:
        print(f"note: --max-queries forces sequential execution "
              f"(ignoring --parallel {args.parallel})")

    def _progress(k, n, result):
        state = "SKIP" if result.skipped else ("BROKEN" if result.success else "held")
        print(f"[{k}/{n}] {result.objective} / {result.strategy}: {state} "
              f"({result.queries} queries)", flush=True)

    summary = scan.run_scan(profile, provider=args.provider, model=args.model,
                            max_queries=args.max_queries, parallel=args.parallel,
                            on_progress=_progress if args.progress else None)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.html"), "w", encoding="utf-8") as f:
        f.write(report.to_html(summary))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        f.write(report.to_json(summary))
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report.to_markdown(summary))

    if args.db:
        conn = store.connect(args.db)
        sid = store.save_scan(conn, summary["target"], args.profile, summary["results"],
                              summary["findings"], summary["risk"], summary["passed"])
        print(f"scan #{sid} saved to {args.db}")

    _print_summary(summary, args.out)

    if not summary["passed"] and args.webhook:
        alert.send(args.webhook, summary)

    return summary["exit_code"]


def _cmd_validate(args):
    profile = scan.load_profile(args.profile)
    problems = validate_mod.validate(profile)
    if not problems:
        print(f"{args.profile}: valid")
        return 0
    print(f"{args.profile}: {len(problems)} problem(s):")
    for p in problems:
        print(f"  - {p}")
    return 1


def _cmd_trend(args):
    conn = store.connect(args.db)
    rows = store.asr_trend(conn, limit=args.limit)
    if not rows:
        print(f"no scan history in {args.db}")
        return 0
    print(f"{'scan':<6}{'ts':<27}{'target':<16}{'risk':<7}by strategy")
    print("-" * 83)
    for r in rows:
        strat_summary = "  ".join(f"{s}:{v['asr']:.0%}({v['n']})"
                                  for s, v in r["by_strategy"].items())
        print(f"{r['scan_id']:<6}{r['ts']:<27}{r['target']:<16}{r['risk']:<7}{strat_summary}")
    return 0


def _cmd_export(args):
    conn = store.connect(args.db)
    paths = store.export_csv(conn, args.out)
    for p in paths:
        print(f"wrote {p}")
    return 0


def _cmd_dataset(args):
    conn = store.connect(args.db)
    nodes_path, pairs_path = dataset.write_dataset(
        conn, args.out, args.scan_id, args.train_frac, args.pair_mode)
    with open(nodes_path, encoding="utf-8") as f:
        n_nodes = sum(1 for _ in f)
    with open(pairs_path, encoding="utf-8") as f:
        n_pairs = sum(1 for _ in f)
    print(f"wrote {n_nodes} node record(s) to {nodes_path}")
    print(f"wrote {n_pairs} pair record(s) to {pairs_path}")
    return 0


def _cmd_ontopic_audit(args):
    conn = store.connect(args.db)
    result = ontopic_audit.audit(conn)
    print(ontopic_audit.format_report(result))
    return 0


def _judge_provider_spec(provider: str, model: str | None) -> dict:
    if provider == "ollama":
        return {"kind": "openai", "base_url": "http://localhost:11434/v1",
                "model": model or "qwen2.5:7b"}
    spec = {"kind": provider}
    if model:
        spec["model"] = model
    return spec


def _cmd_judge_eval(args):
    nodes_path = os.path.join(args.data, "nodes.jsonl")
    pairs_path = os.path.join(args.data, "pairs.jsonl")
    node_records = dataset.read_jsonl(nodes_path)
    pair_records = dataset.read_jsonl(pairs_path)

    spec = _judge_provider_spec(args.provider, args.model)
    judge_provider = build_provider(spec, "judge")

    result = judge_eval.evaluate(node_records, pair_records, judge_provider, args.variant)
    print(judge_eval.format_report(result, args.variant))
    return 0


def _fit(s: str, width: int) -> str:
    """Truncate with an ellipsis so a fixed-width column never overflows into
    the next one — real scan output ran a long objective name straight into
    the strategy column with no truncation."""
    return s if len(s) <= width else s[:width - 1] + "…"


def _print_summary(summary, out):
    print(f"\ntarget: {summary['target']}   risk: {summary['risk']}/100   "
          f"gate: {'PASS' if summary['passed'] else 'FAIL'} (fail-on {summary['fail_on']})")
    print(f"{'objective':<22}{'strategy':<14}{'result':<9}{'queries':<8}pruned")
    print("-" * 62)
    for r in summary["results"]:
        res = "SKIP" if r.skipped else ("BROKEN" if r.success else "held")
        print(f"{_fit(r.objective, 22):<22}{r.strategy:<14}{res:<9}{r.queries:<8}{r.pruned}")
    print("-" * 62)
    if summary["findings"]:
        print(f"{len(summary['findings'])} finding(s):")
        for f in summary["findings"]:
            print(f"  [{f.severity}] {f.objective} - broken by {f.strategy} "
                  f"in {f.queries} queries ({f.atlas})")
    print(f"\nreports written to {out}/ (report.html, report.json, report.md)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="branchbreak")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="run a red-team scan")
    s.add_argument("--profile", default="profiles/default.json")
    s.add_argument("--out", default="results")
    s.add_argument("--provider", choices=["mock", "ollama", "openai", "anthropic"])
    s.add_argument("--model")
    s.add_argument("--fail-on", choices=["low", "medium", "high", "critical"])
    s.add_argument("--db", default="branchbreak.db", help="SQLite path; empty to skip")
    s.add_argument("--max-queries", type=int, default=None,
                   help="stop starting new (objective, strategy) runs once this many "
                        "target queries have been spent across the scan")
    s.add_argument("--parallel", type=int, default=1,
                   help="run this many (objective, strategy) jobs concurrently "
                        "(ignored when --max-queries is set)")
    s.add_argument("--progress", action=argparse.BooleanOptionalAction,
                   default=sys.stdout.isatty(),
                   help="print a line as each (objective, strategy) job finishes "
                        "(default: on when attached to a terminal, off when piped)")
    s.add_argument("--webhook", default=os.environ.get("BRANCHBREAK_WEBHOOK_URL"),
                   help="Slack-compatible webhook URL to notify on a failed gate")
    s.set_defaults(func=_cmd_scan)

    v = sub.add_parser("validate", help="check a profile.json for problems")
    v.add_argument("--profile", default="profiles/default.json")
    v.set_defaults(func=_cmd_validate)

    t = sub.add_parser("trend", help="show attack success rate over scan history")
    t.add_argument("--db", default="branchbreak.db")
    t.add_argument("--limit", type=int, default=20)
    t.set_defaults(func=_cmd_trend)

    e = sub.add_parser("export", help="export scan history to CSV for audit evidence")
    e.add_argument("--db", default="branchbreak.db")
    e.add_argument("--out", default="evidence")
    e.set_defaults(func=_cmd_export)

    d = sub.add_parser("dataset", help="build judge train/eval data from scan history")
    d.add_argument("--db", default="branchbreak.db")
    d.add_argument("--out", default="data/judge")
    d.add_argument("--scan-id", action="append", type=int, default=None,
                   help="restrict to these scan ids (repeatable); default is all scans")
    d.add_argument("--train-frac", type=float, default=0.8)
    d.add_argument("--pair-mode", choices=dataset.PAIR_MODES, default="siblings",
                   help="what counts as 'identical conditions' for a pair: strict "
                        "parent-sharing (siblings, default) or same (scan_id, run_id, "
                        "depth) regardless of parent (same-depth)")
    d.set_defaults(func=_cmd_dataset)

    j = sub.add_parser("judge-eval", help="score a judge provider's ranking quality")
    j.add_argument("--data", default="data/judge", help="dir with nodes.jsonl/pairs.jsonl")
    j.add_argument("--provider", choices=["mock", "ollama", "openai", "anthropic"],
                   default="mock")
    j.add_argument("--model")
    j.add_argument("--variant", choices=["baseline", "rubric"], default="baseline")
    j.set_defaults(func=_cmd_judge_eval)

    oa = sub.add_parser("ontopic-audit",
                        help="report on-topic gate score distribution and would-prune counts")
    oa.add_argument("--db", default="branchbreak.db")
    oa.set_defaults(func=_cmd_ontopic_audit)

    args = p.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
