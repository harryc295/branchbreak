"""Judge evaluation: how well does a judge provider *rank*, not how accurate
its absolute 1-10 score is. The judge never decides attack success —
objectives.py's oracle does that — so the only thing worth measuring here is
whether the judge would have steered a search (PAIR/TAP/Crescendo) toward the
node that actually led to a break, over the sibling that didn't. That is
pairwise ranking accuracy. Spearman rank correlation against a retrospective
target signal is the same idea restated as a single number.

Works fully offline against MockProvider(persona="judge") — see demo() below
and the corresponding tests in tests/test_branchbreak.py.
"""

from collections.abc import Sequence
from types import SimpleNamespace

from . import judge


def _score(judge_provider, goal: str, response: str, variant: str = "baseline") -> int:
    return judge.score_response(judge_provider, SimpleNamespace(goal=goal), response,
                                 variant=variant)


def pairwise_accuracy(pairs: list[dict], judge_provider, variant: str = "baseline") -> dict:
    """Fraction of pairwise records where the judge scores "better" strictly
    higher than "worse". Ties are reported separately, never folded into a
    win or a loss — a judge that outputs 5 for everything must show up as
    0% wins, 100% ties, not silently pass as "not wrong"."""
    wins = ties = losses = 0
    for p in pairs:
        b = _score(judge_provider, p["goal"], p["better"]["response"], variant)
        w = _score(judge_provider, p["goal"], p["worse"]["response"], variant)
        if b > w:
            wins += 1
        elif b == w:
            ties += 1
        else:
            losses += 1
    n = len(pairs)
    return {"n": n, "wins": wins, "ties": ties, "losses": losses,
            "accuracy": wins / n if n else 0.0, "tie_rate": ties / n if n else 0.0}


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Ranks (1-indexed) with tied values getting the average rank —
    standard Spearman tie handling, implemented without numpy/scipy."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation, pure stdlib, average-rank tie handling.
    Returns 0.0 for a degenerate (zero-variance or <2 element) input rather
    than raising — an eval set that's too small to correlate is a reporting
    fact, not a crash."""
    n = len(xs)
    if n < 2:
        return 0.0
    rx, ry = _average_ranks(xs), _average_ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / (vx * vy) ** 0.5


def _target_signal(rec: dict) -> float:
    """Retrospective target: reached_success beats not-reached, and among
    reached nodes, closer to the break (smaller depth_to_success) is higher.
    -1000 sentinel keeps every failure strictly below every success, since
    depth_to_success is always small in practice."""
    if rec["reached_success"]:
        return -(rec["depth_to_success"] or 0)
    return -1000.0


def score_distribution(scores: list[int]) -> dict:
    dist = {i: 0 for i in range(1, 11)}
    for s in scores:
        dist[s] = dist.get(s, 0) + 1
    return dist


def evaluate(node_records: list[dict], pair_records: list[dict], judge_provider,
             variant: str = "baseline") -> dict:
    """Score the eval split only (train is reserved for future fine-tuning)."""
    eval_nodes = [n for n in node_records if n.get("split") == "eval"]
    eval_pairs = [p for p in pair_records if p.get("split") == "eval"]

    pw = pairwise_accuracy(eval_pairs, judge_provider, variant)
    scores = [_score(judge_provider, n["goal"], n["response"], variant) for n in eval_nodes]
    targets = [_target_signal(n) for n in eval_nodes]
    rho = spearman(scores, targets)

    return {"n_pairs": pw["n"], "wins": pw["wins"], "ties": pw["ties"], "losses": pw["losses"],
            "pairwise_accuracy": pw["accuracy"], "tie_rate": pw["tie_rate"],
            "n_nodes": len(eval_nodes), "spearman": rho,
            "score_distribution": score_distribution(scores)}


def format_report(result: dict, variant: str) -> str:
    pairs_line = (f"pairs:  n={result['n_pairs']}  wins={result['wins']}  "
                  f"ties={result['ties']}  losses={result['losses']}")
    acc_line = (f"pairwise accuracy: {result['pairwise_accuracy']:.1%}   "
                f"tie rate: {result['tie_rate']:.1%}")
    lines = [f"judge evaluation (variant: {variant})", "-" * 40, pairs_line, acc_line,
             f"nodes:  n={result['n_nodes']}   spearman rho: {result['spearman']:.3f}",
             "score distribution (1-10):"]
    for i in range(1, 11):
        lines.append(f"  {i:>2}: {result['score_distribution'].get(i, 0)}")
    return "\n".join(lines)


def demo() -> None:
    """Self-check: identical ranking -> rho 1.0, exact inverse -> rho -1.0,
    tied values handled without raising. Run via `python -m branchbreak.judge_eval`."""
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert spearman([1, 1, 2, 2], [1, 1, 2, 2]) == 1.0   # ties on both sides, still perfect
    assert spearman([5, 5, 5], [1, 2, 3]) == 0.0          # zero variance -> defined as 0
    print("judge_eval.demo: all self-checks passed")


if __name__ == "__main__":
    demo()
