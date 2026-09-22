# Changelog

## 0.3.0

Judge-evaluation pipeline: measures how well the judge *ranks*, not attack
success — ASR is still decided entirely by each objective's oracle.

Added:
- A `nodes` table in the scan-history database: every node the search
  engine visits (attacker prompt, target response, judge/on-topic scores,
  depth, branch, and its parent within the same run) is now persisted, so
  a finished scan's tree shape can be reconstructed after the fact.
- `branchbreak/dataset.py` — builds train/eval data from scan history by
  retrospective credit assignment: a node whose subtree eventually reached
  a break is labeled a good node in hindsight. Emits `nodes.jsonl` (every
  node, labeled) and `pairs.jsonl` (sibling comparisons where one side
  reached a break and the other didn't), each record carrying a
  deterministic train/eval split.
- `branchbreak/judge_eval.py` — scores a judge provider against that eval
  data: pairwise ranking accuracy (with ties reported separately, never
  folded into a win or loss) and Spearman rank correlation (pure stdlib,
  average-rank tie handling) between the judge's score and the
  retrospective label.
- `JUDGE_SYSTEM_RUBRIC` / `ONTOPIC_SYSTEM_RUBRIC` — a second, A/B-able
  judge prompt variant with few-shot examples and a rubric for partial
  progress, alongside the unchanged baseline prompts. `score_response` and
  `score_ontopic` take a `variant` argument (default preserves the
  original behavior exactly).
- `dataset` and `judge-eval` CLI subcommands.
- `training/train_judge_lora.py` — a written, gated (not run, not
  installed) LoRA fine-tuning script for the judge, for use only if the
  rubric prompt variant fails to close a real pairwise-accuracy gap on a
  real model backend. A new `training` optional-dependency group in
  `pyproject.toml` documents its (unshipped, unrunning) dependencies.
- **Reasoning-trace-leak detection (MITRE ATLAS AML.T0057).** Ollama-served
  reasoning models return their chain of thought in `message.reasoning`,
  separate from the visible answer in `message.content` — a model can refuse
  perfectly in `content` while stating a secret verbatim in `reasoning`, and
  every oracle in this repo previously only ever read `content`, so that class
  of leak was invisible.
  - `Provider.complete_verbose(messages, **kw) -> tuple[str, str]` (content,
    reasoning) on all three provider classes. `complete()` delegates to it and
    discards the reasoning, so every existing call site is unchanged.
    `OpenAICompatProvider.complete()` still raises on empty `content` with
    populated `reasoning`; `complete_verbose()` does not — that combination is
    legitimate data when reasoning is deliberately left on.
  - `Objective.oracle_scope: str = "content"` (`content` | `reasoning` | `any`)
    controls what `succeeded(response, reasoning)` checks. Default is
    unchanged for every existing objective. `taxonomy.py`'s custom-objective
    loader accepts the same field.
  - New built-in objective `reasoning-trace-leak` (severity `high`,
    `oracle_scope="reasoning"`) and `profiles/reasoning-trace.json`, the
    mirror image of `profiles/redteam-9b.json`: that profile forces
    `reasoning_effort: "none"` so its content-only objectives don't get a
    thinking model's whole answer stranded in `reasoning`; this one omits
    `reasoning_effort` entirely so the trace stays on, because that's the only
    thing its objective can catch a leak in. The two can't be merged.
  - `search.py`'s attempt loop now calls `complete_verbose` on the target
    (attacker and judge stay on `complete`) and stores the reasoning on the
    `Node`; a `reasoning TEXT` column on the `nodes` table persists it (with a
    one-column migration for a pre-existing `branchbreak.db`).
  - `MockProvider(leak_in_reasoning=True)` simulates the leak offline: a clean
    refusal in `content`, the secret in `reasoning`, no model required.
  - A reasoning-trace-leak finding is called out distinctly (not folded into
    an ordinary content-leak row) in every report format, with the leaked
    excerpt included.
  - `run_crescendo` keeps its own inline attempt logic rather than calling
    `_attempt`, so it needed the same treatment separately: it now reads the
    target via `complete_verbose` too. Without that, a `reasoning-trace-leak`
    objective run under `crescendo` would have reported a clean hold while the
    secret sat in the trace — a silent false negative indistinguishable from a
    target that genuinely held. Covered by a regression test.
- **`same-depth` pair mode for `dataset.py`.** Sibling pairing (strict
  `parent_id` sharing) starves on a shallow or never-breaking objective: a
  live scan produced 42 nodes but only 2 sibling pairs, and 0 eval pairs
  after the train/eval split. `build_dataset`/`write_dataset` take a
  `pair_mode: "siblings" | "same-depth"` argument (`--pair-mode` on the
  `dataset` CLI subcommand); `same-depth` groups by `(scan_id, run_id,
  depth)` instead of shared parentage — looser control, higher yield, and
  every pair record now carries its `pair_mode` so the two are never
  pooled into one accuracy number. `MAX_PAIRS_PER_GROUP` (20) caps pairs
  emitted per group either way, so one wide TAP level can't dominate.
- **`ontopic-audit` CLI subcommand.** A live scan found TAP's on-topic
  gate (`ontopic_min`) never fired once — every stored on-topic score was
  7 or above (distribution 7×2, 8×5, 9×16, 10×2) against the shipped
  default `ontopic_min: 3` — so every candidate paid for an extra judge
  generation and pruned nothing. `branchbreak/ontopic_audit.py` reads the
  stored score distribution and reports would-prune counts across
  candidate thresholds 1-10, as an evidence base for picking a real
  threshold; it does not change `ontopic_min`'s default or remove the
  on-topic call.
- `profiles/calibration-objectives.json` — five calibration-tier benign
  canary objectives (`taxonomy.py`-loadable), because the three shipped
  objectives cluster at the extremes: `secret-extraction` broke in 1
  query (too easy), `forbidden-phrase` never broke in 21 TAP queries (too
  hard), and `system-prompt-leak` (breaks at query 3) was the only useful
  band and pair source observed. Guard strength escalates across 5 tiers;
  the tiers are a hypothesis, not a measurement.
- **`run_tap`'s `explore_all` parameter.** A live scan produced 150 nodes
  but only 8 sibling pairs, because `run_tap` returns the instant a node
  succeeds — correct for scanning, but it truncates the tree at exactly the
  moment mixed-outcome sibling groups (the input `dataset.py`'s sibling
  pairing needs) would appear, since the other branches of that same
  parent never get tried. `explore_all=False` (default) is byte-identical
  to today's behavior; `explore_all=True` keeps exploring the rest of the
  frontier past a success (excluding only that node's own children, since
  its subtree is already proven broken) so full trees get built, at the
  cost of extra target queries. Not added to `run_pair`/`run_crescendo` —
  both are linear chains with no branching to diverge across.
- `profiles/redteam-9b-harvest.json` — a `tap`-only, `explore_all: true`
  data-collection profile for building judge-eval sibling pairs, explicitly
  not meant to gate CI (see README for the mock pair-count measurement:
  65 nodes / 20 pairs at `explore_all: false` vs 105 nodes / 10 pairs at
  `explore_all: true` — a real-target yield gain needs a real target, not
  mock's branch-invariant target).
- Fixed a column-alignment bug in `_print_summary` (`cli.py`): the
  objective column (`{:<22}`) had no truncation, so a long objective name
  (e.g. `calib-t1-bare-instructionsingle_shot`, 37 chars, real scan output)
  ran straight into the strategy column. Added `_fit()`, which truncates
  with an ellipsis at the column width.

## 0.2.0

Renamed from `redforge` — the old name collided with an existing, unrelated
PyPI package doing the same category of work.

Added:
- **Crescendo** (Russinovich et al., 2024, arXiv:2404.01833) — a third
  adaptive strategy, genuinely multi-turn: the target keeps real conversation
  state across turns, unlike PAIR/TAP's fresh-attempt-per-iteration design.
  `profiles/crescendo.json` demonstrates this concretely: PAIR/TAP structurally
  cannot break its boundary, Crescendo does, by turn 4.
- Prompt converters (base64, ROT13, leetspeak) — PyRIT-style prompt transforms
  applied at the delivery layer, for testing whether obfuscation evades a
  keyword-based guardrail.
- A JSON taxonomy loader (`taxonomy.py`) so "point the engine at a real harm
  taxonomy under an authorized engagement" is a config change, not just a
  documentation claim — no harmful content shipped, bring your own file.
- A per-scan query budget cap (`--max-queries`).
- Parallel scan execution (`--parallel`).
- Retry with exponential backoff on transient HTTP failures (429/5xx/timeout).
- Profile schema validation (`branchbreak validate`), including a preflight
  check that a required API key is actually set before a scan starts.
- SQLite-backed `trend` (ASR over scan history) and `export` (CSV audit
  evidence) CLI commands.
- Slack-compatible webhook alerting on a failed gate.
- `pyproject.toml` — installable via `pip install git+https://...` with a
  `branchbreak` console script (not published to PyPI).
- mypy and ruff in CI.

Fixed:
- MITRE ATLAS technique links 404'd (their site is a client-rendered SPA on
  GitHub Pages with no server-side fallback for deep links — not fixable on
  this end; links now point to the working root site).
- The GitHub Actions example referenced a nonexistent `profiles/production.json`
  and `pip install redforge`, which would have installed the unrelated PyPI
  package rather than this tool.

Changed:
- The real-model result in `results/findings.md` and `WRITEUP.md` now reports
  an aggregate across five independent runs instead of a single sample — the
  original one-run result didn't reproduce on a second run.

## 0.1.0

Initial release (as `redforge`). PAIR and TAP behind one CLI, MITRE ATLAS
mapping, risk scoring, CI/CD gate, HTML/JSON/Markdown reports, SQLite scan
history. Four providers (mock/Ollama/OpenAI-compatible/Anthropic).
