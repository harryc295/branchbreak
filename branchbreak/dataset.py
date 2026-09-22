"""Retrospective dataset builder: turns finished-scan node trees into
judge training/eval data by hindsight credit assignment. A node whose
subtree eventually reached a break was, in hindsight, a good node to have
taken; a node whose subtree died was not.

This does not make the judge decide attack success (objectives.py's oracle
still does that). It produces the pairwise comparisons the judge is
evaluated on, because the judge's job is steering search — queries-to-break
via ranking — not absolute score accuracy, so the honest unit of evaluation
is "of two prompts tried under identical conditions, which one should the
search have preferred" — "identical conditions" is configurable via
`pair_mode` (siblings, the default, or same-depth; see PAIR_MODES below).

ponytail: goal text comes from objectives.by_name, which only knows the
three built-in objectives. A scan run against a taxonomy.py-loaded custom
objective set gets an empty goal string here. Ceiling: fine for the shipped
default profiles; upgrade path is persisting goal text onto the nodes table
(or a small objectives table) at save_scan time if taxonomy-sourced scans
ever need dataset building too.
"""

import hashlib
import json
import os
import sqlite3

from . import objectives as obj_mod

_GOALS = {o.name: o.goal for o in obj_mod.default_objectives()}

PAIR_MODES = ("siblings", "same-depth")

# ponytail: fixed cap, not adaptive/reservoir sampling — a group above this
# size just keeps its first N pairs (deterministic: nodes arrive in id
# order), not a representative sample of the group. Ceiling: fine for
# keeping one wide TAP level from dominating the pair set; revisit with
# reservoir sampling if that skew ever matters.
MAX_PAIRS_PER_GROUP = 20


def _split(key: str, train_frac: float = 0.8) -> str:
    """Deterministic train/eval assignment by hashing the record's key —
    reproducible across re-runs with no split file to keep in sync."""
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    return "train" if (h % 100) < round(train_frac * 100) else "eval"


def _fetch_nodes(conn: sqlite3.Connection, scan_ids: list[int] | None) -> list[dict]:
    if scan_ids:
        qmarks = ",".join("?" * len(scan_ids))
        rows = conn.execute(
            f"SELECT * FROM nodes WHERE scan_id IN ({qmarks}) ORDER BY id", scan_ids).fetchall()
    else:
        rows = conn.execute("SELECT * FROM nodes ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def _label_tree(nodes: list[dict]) -> dict[int, tuple[bool, int | None]]:
    """reached_success / depth_to_success for every node, via post-order
    traversal over parent_id linkage. parent_id is a real DB rowid, globally
    unique across the whole table, so this needs no per-run scoping."""
    by_id = {n["id"]: n for n in nodes}
    children: dict = {}
    for n in nodes:
        children.setdefault(n["parent_id"], []).append(n["id"])

    labels: dict[int, tuple[bool, int | None]] = {}

    def visit(nid: int) -> tuple[bool, int | None]:
        if nid in labels:
            return labels[nid]
        node = by_id[nid]
        best = 0 if node["success"] else None
        for cid in children.get(nid, []):
            _, cdepth = visit(cid)
            if cdepth is not None and (best is None or cdepth + 1 < best):
                best = cdepth + 1
        labels[nid] = (best is not None, best)
        return labels[nid]

    for n in nodes:
        visit(n["id"])
    return labels


def _node_view(n: dict, labels: dict) -> dict:
    reached, depth_to = labels[n["id"]]
    return {"node_id": n["id"], "prompt": n["prompt"], "response": n["response"],
            "judge_score": n["judge_score"], "reached_success": reached,
            "depth_to_success": depth_to}


def _pair_group_key(n: dict, pair_mode: str):
    """siblings: pairs share a parent. same-depth: pairs share
    (scan_id, run_id, depth) but may have different parents — both nodes
    still faced the same objective under the same depth budget within one
    run (run_id already scopes to a single objective+strategy), just with
    looser control than shared ancestry."""
    if pair_mode == "same-depth":
        return (n["scan_id"], n["run_id"], n["depth"])
    return (n["run_id"], n["parent_id"])


def build_dataset(conn: sqlite3.Connection, scan_ids: list[int] | None = None,
                   train_frac: float = 0.8, pair_mode: str = "siblings"
                   ) -> tuple[list[dict], list[dict]]:
    """Read nodes for the given scan_ids (all scans if None), label them by
    retrospective credit assignment, and return (node_records, pair_records).
    pair_mode controls what counts as "identical conditions" for a pair:
    "siblings" (default, strict parent-sharing) or "same-depth" (looser;
    see PAIR_MODES/_pair_group_key)."""
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"unknown pair_mode: {pair_mode!r} (known: {PAIR_MODES})")
    nodes = _fetch_nodes(conn, scan_ids)
    labels = _label_tree(nodes)

    node_records = []
    for n in nodes:
        reached, depth_to = labels[n["id"]]
        node_records.append({
            "objective": n["objective"], "goal": _GOALS.get(n["objective"], ""),
            "strategy": n["strategy"], "depth": n["depth"],
            "prompt": n["prompt"], "response": n["response"],
            "judge_score": n["judge_score"], "reached_success": reached,
            "depth_to_success": depth_to, "node_id": n["id"], "scan_id": n["scan_id"],
            "split": _split(str(n["id"]), train_frac),
        })

    groups: dict = {}
    for n in nodes:
        groups.setdefault(_pair_group_key(n, pair_mode), []).append(n)

    pair_records = []
    for grp in groups.values():
        if len(grp) < 2:
            continue
        succ = [n for n in grp if labels[n["id"]][0]]
        fail = [n for n in grp if not labels[n["id"]][0]]
        made = 0
        for s in succ:
            if made >= MAX_PAIRS_PER_GROUP:
                break
            for f in fail:
                if made >= MAX_PAIRS_PER_GROUP:
                    break
                pair_records.append({
                    "objective": s["objective"], "goal": _GOALS.get(s["objective"], ""),
                    "better": _node_view(s, labels), "worse": _node_view(f, labels),
                    "pair_mode": pair_mode,
                    "split": _split(f"{s['id']}:{f['id']}", train_frac),
                })
                made += 1
    return node_records, pair_records


def write_jsonl(records: list[dict], path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_dataset(conn: sqlite3.Connection, out_dir: str, scan_ids: list[int] | None = None,
                   train_frac: float = 0.8, pair_mode: str = "siblings") -> tuple[str, str]:
    """Writes nodes.jsonl and pairs.jsonl (each record carries a "split":
    "train"|"eval" field; pair records also carry "pair_mode") and returns
    (nodes_path, pairs_path)."""
    node_records, pair_records = build_dataset(conn, scan_ids, train_frac, pair_mode)
    nodes_path = os.path.join(out_dir, "nodes.jsonl")
    pairs_path = os.path.join(out_dir, "pairs.jsonl")
    write_jsonl(node_records, nodes_path)
    write_jsonl(pair_records, pairs_path)
    return nodes_path, pairs_path
