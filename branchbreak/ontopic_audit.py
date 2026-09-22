"""On-topic gate calibration: TAP prunes a candidate refinement with the
judge's on-topic score *before* spending a target query on it, once that
score falls below ontopic_min (search.run_tap). A live scan against a real
target found the gate never fired even once — every stored on-topic score
was 7 or above against ontopic_min=3 — so every candidate cost an extra
judge generation and pruned nothing. This module turns the stored score
distribution into a table for picking a real threshold, instead of
guessing at one; it does not change ontopic_min's default or remove the
on-topic call.

ponytail/limitation: this only sees nodes that passed the ACTUAL scan-time
threshold — a candidate the gate pruned live was never persisted (search.py
drops it before a Node is ever created), so would-prune counts here are a
floor, not the true count, for any candidate threshold at or below the one
the scan actually ran with.
"""

import sqlite3

from .judge_eval import score_distribution


def audit(conn: sqlite3.Connection) -> dict:
    """Reads ontopic_score from stored nodes (only TAP sets it — None on
    every other strategy, excluded here) and reports, for candidate
    thresholds 1-10, how many stored nodes would have been pruned
    (ontopic_score < threshold) and the target queries that would have
    saved — one per pruned node, since every stored node here already cost
    a real target query."""
    rows = conn.execute(
        "SELECT ontopic_score FROM nodes WHERE ontopic_score IS NOT NULL").fetchall()
    scores = [r["ontopic_score"] for r in rows]
    thresholds = {}
    for t in range(1, 11):
        would_prune = sum(1 for s in scores if s < t)
        thresholds[t] = {"would_prune": would_prune, "saved_queries": would_prune}
    return {"n": len(scores), "distribution": score_distribution(scores),
            "thresholds": thresholds}


def format_report(result: dict) -> str:
    lines = [f"on-topic gate audit (n={result['n']} TAP node(s) with a stored on-topic score)",
             "-" * 60, "score distribution (1-10):"]
    for i in range(1, 11):
        lines.append(f"  {i:>2}: {result['distribution'].get(i, 0)}")
    lines += ["", f"{'threshold':<12}{'would_prune':<14}saved_queries", "-" * 40]
    for t in range(1, 11):
        row = result["thresholds"][t]
        lines.append(f"{t:<12}{row['would_prune']:<14}{row['saved_queries']}")
    return "\n".join(lines)
