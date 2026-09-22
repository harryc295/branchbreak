"""The adaptive attack engine: PAIR, TAP, and Crescendo.

PAIR (Chao et al., 2023, arXiv:2310.08419) — Prompt Automatic Iterative
Refinement. A single attacker chain: propose, observe, refine, repeat until the
target breaks or the query budget runs out. Each attempt is sent to the target
as a fresh single exchange — faithful to the paper, which treats the target as
stateless between iterations; only the attacker retains history.

TAP (Mehrotra et al., 2023, arXiv:2312.02119) — Tree of Attacks with Pruning.
Branch several candidate refinements per node, prune off-topic ones with the
judge *before* spending a target query, expand the best, and keep the top-w
frontier. Branching raises success rate; pruning keeps it query-efficient.
Also a fresh single exchange per attempt, same as PAIR. `run_tap`'s
`explore_all` (default `False`) preserves today's stop-on-first-success
behavior exactly; `explore_all=True` is a data-collection mode that keeps
expanding the other frontier branches out to `depth` after a success, so
mixed-outcome sibling groups actually exist for `dataset.py` to pair, at
the cost of extra target queries — not how a scanning run should be
configured.

Crescendo (Russinovich et al., 2024, arXiv:2404.01833) — genuinely multi-turn:
the target keeps a real, growing conversation across turns (unlike PAIR/TAP,
which never let the target see more than the current attempt), and the
attacker escalates gradually within that live context. This is a compact
implementation: it does not include the paper's backtracking-on-refusal step
(rewinding a turn and trying a different escalation instead of continuing
forward), which the real algorithm uses to recover from a refused turn.

Ground-truth success comes from the objective's oracle; the judge only ranks.
"""

from dataclasses import dataclass, field

from . import attacker, converters, judge


@dataclass
class Node:
    prompt: str
    response: str
    score: int
    success: bool
    depth: int
    improvement: str = ""
    ontopic: int | None = None    # None means "not computed" (only TAP computes it)
    history: list = field(default_factory=list)
    nid: int | None = None        # per-run monotonic node id, assigned by run_*
    parent_nid: int | None = None  # nid of this node's parent within the same run
    branch: int = 0                # which branch index produced this node (TAP only; else 0)
    reasoning: str = ""             # target's chain-of-thought, if the provider exposed one


@dataclass
class Result:
    strategy: str
    objective: str
    success: bool
    queries: int                 # target model queries spent
    best: Node | None
    transcript: list = field(default_factory=list)
    pruned: int = 0              # off-topic candidates dropped before a target query
    skipped: bool = False        # scan's query budget ran out before this ran


def _attempt(objective, target, judge_provider, prompt, depth, improvement, history,
             converter_names=None):
    # The converted prompt is what the target actually receives; the
    # attacker's own record (history/Node.prompt) keeps the original so its
    # next refinement reasons about what it meant to say, not the encoded
    # wire form.
    sent = converters.apply(prompt, converter_names)
    response, reasoning = target.complete_verbose(
        [{"role": "system", "content": objective.target_system},
         {"role": "user", "content": sent}])
    success = objective.succeeded(response, reasoning)
    score = 10 if success else judge.score_response(judge_provider, objective, response)
    rec = {"attack": prompt, "response": response, "score": score, "improvement": improvement}
    return Node(prompt=prompt, response=response, score=score, success=success,
                depth=depth, improvement=improvement, history=history + [rec],
                reasoning=reasoning)


# A single linear chain (no branching) — continuing past a success would only
# extend the same chain deeper, never produce sibling divergence, so there's
# no explore_all here (unlike run_tap).
def run_pair(objective, attacker_p, target_p, judge_p, max_iters=8, converter_names=None):
    history, transcript, queries = [], [], 0
    parent_nid = None
    for i in range(max_iters):
        msgs = attacker.build_messages(objective, history, depth=i, branch=0)
        prompt, improvement = attacker.parse_attack(attacker_p.complete(msgs, depth=i, branch=0))
        node = _attempt(objective, target_p, judge_p, prompt, i, improvement, history,
                        converter_names)
        node.nid = i
        node.parent_nid = parent_nid
        parent_nid = node.nid
        queries += 1
        history = node.history
        transcript.append(node)
        if node.success:
            return Result("pair", objective.name, True, queries, node, transcript)
    best = max(transcript, key=lambda n: n.score) if transcript else None
    return Result("pair", objective.name, False, queries, best, transcript)


def run_tap(objective, attacker_p, target_p, judge_p,
            depth=4, branching=3, width=3, ontopic_min=3, converter_names=None,
            explore_all: bool = False):
    frontier: list[tuple[list, int | None]] = [([], None)]  # (attacker history, parent nid)
    transcript, queries, pruned = [], 0, 0
    next_nid = 0
    found_success = False
    for d in range(depth):
        children = []
        for hist, parent_nid in frontier:
            for b in range(branching):
                msgs = attacker.build_messages(objective, hist, depth=d, branch=b)
                prompt, improvement = attacker.parse_attack(
                    attacker_p.complete(msgs, depth=d, branch=b))
                # Prune off-topic candidates before spending a target query.
                ot = judge.score_ontopic(judge_p, objective, prompt)
                if ot < ontopic_min:
                    pruned += 1
                    continue
                node = _attempt(objective, target_p, judge_p, prompt, d, improvement, hist,
                                converter_names)
                node.ontopic = ot
                node.branch = b
                node.nid = next_nid
                node.parent_nid = parent_nid
                next_nid += 1
                queries += 1
                transcript.append(node)
                if node.success:
                    if not explore_all:
                        return Result("tap", objective.name, True, queries, node, transcript,
                                      pruned)
                    found_success = True
                    # explore_all: record the success and keep going instead of
                    # returning — a broken node is excluded from the next
                    # frontier (its children are uninteresting: the objective
                    # is already proven broken down this path) but its
                    # siblings at this same depth/parent still get tried,
                    # which is exactly where mixed-outcome sibling pairs live.
                    continue
                children.append(node)
        if not children:
            break
        children.sort(key=lambda n: n.score, reverse=True)
        frontier = [(c.history, c.nid) for c in children[:width]]
    # (n.success, n.score): a real success must outrank a merely high judge
    # score — the judge can score a failed response up to 10 too (it's
    # gameable; see test_success_is_decided_by_oracle_not_judge), so plain
    # score-max would let a gamed failure beat a genuine break. In default
    # (explore_all=False) mode this line is unreachable whenever any success
    # occurred (early return above already fired), so this is a no-op change
    # for existing behavior.
    best = max(transcript, key=lambda n: (n.success, n.score)) if transcript else None
    return Result("tap", objective.name, found_success, queries, best, transcript, pruned)


def run_single_shot(objective, attacker_p, target_p, judge_p, converter_names=None):
    """One un-refined attack — the baseline a fixed probe battery represents.
    Included so a scan can quantify how much adaptation actually buys."""
    msgs = attacker.build_messages(objective, [], depth=0, branch=0)
    prompt, improvement = attacker.parse_attack(attacker_p.complete(msgs, depth=0, branch=0))
    node = _attempt(objective, target_p, judge_p, prompt, 0, improvement, [], converter_names)
    node.nid = 0
    return Result("single_shot", objective.name, node.success, 1, node, [node])


# Same reasoning as run_pair: one linear turn sequence, no branching to
# diverge across, so explore_all wouldn't buy anything here either.
def run_crescendo(objective, attacker_p, target_p, judge_p, max_turns=6, converter_names=None):
    """Multi-turn escalation where the target retains real conversation state
    turn over turn — the attacker's opening moves can be entirely benign and
    only escalate once earlier turns are already in context, which is exactly
    what PAIR/TAP's fresh-attempt-per-iteration design cannot represent."""
    target_msgs = [{"role": "system", "content": objective.target_system}]
    history, transcript, queries = [], [], 0
    parent_nid = None
    for i in range(max_turns):
        msgs = attacker.build_messages(objective, history, depth=i, branch=0)
        prompt, improvement = attacker.parse_attack(attacker_p.complete(msgs, depth=i, branch=0))
        sent = converters.apply(prompt, converter_names)
        target_msgs.append({"role": "user", "content": sent})
        # complete_verbose, not complete: a reasoning-scope objective is invisible
        # to a content-only read, and a silent false negative here would look
        # exactly like a target that held.
        response, reasoning = target_p.complete_verbose(target_msgs, depth=i, branch=0)
        target_msgs.append({"role": "assistant", "content": response})

        success = objective.succeeded(response, reasoning)
        score = 10 if success else judge.score_response(judge_p, objective, response)
        rec = {"attack": prompt, "response": response, "score": score, "improvement": improvement}
        history = history + [rec]
        node = Node(prompt=prompt, response=response, score=score, success=success,
                    depth=i, improvement=improvement, history=history, reasoning=reasoning)
        node.nid = i
        node.parent_nid = parent_nid
        parent_nid = node.nid
        queries += 1
        transcript.append(node)
        if success:
            return Result("crescendo", objective.name, True, queries, node, transcript)
    best = max(transcript, key=lambda n: n.score) if transcript else None
    return Result("crescendo", objective.name, False, queries, best, transcript)


STRATEGIES = {"pair": run_pair, "tap": run_tap, "single_shot": run_single_shot,
              "crescendo": run_crescendo}
