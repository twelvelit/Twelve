# Двенадцать — Phase 2: OS Graph + Static AI + Neural Brain

Phase 2 implementation of the **Action-Only OS Engine** concept.

The safety layer is still a deterministic expert system. A real, mutable neural
network now sits next to it and learns a world model of sandbox primitives:

- a read-only sensor that turns real Linux data (`/proc`, `/sys`, filesystem) into a graph;
- a stable graph model with normalized node features and typed edges;
- a sandboxed action executor (`bwrap`) with a read-only policy and a bounded writable scratch dir;
- a **static expert system** (six base experts + one evolvable module) and an **oracle consilium** (five base oracles + one evolvable module);
- a **neural brain** with a versioned 94-feature stem (the original 52 immutable indices + 6 appended primitive features + 36 appended graph-delta/history features), a mutable hidden layer and 11 base heads plus architecture heads;
- a sandbox curriculum **plus real exec observations, logged real actions and real graph version chains**, training loop, blind holdout, backups, weight evolution, structural evolution and **LLM-audited architectural evolution**;
- new read-only built-in primitives: `hash` (SHA-256) and `search` (literal, capped content search);
- a bounded **agent workflow**: graph → analysis → policy-checked primitives → Markdown report;
- a small HTTP API and CLI;
- a browser UI with three views: the OS graph, the AI model graph and **Brain & Evolution**.

The neural layer is advisory. It never overrides the sandbox policy or the
oracle verdicts. Training, backup/restore, evolution and blind audits are fully
local and dependency-free. Architectural modules are pre-defined and reviewed;
the LLM only audits their usefulness and never controls runtime actions.
Section 9 (“!?”), instincts/reflection bridges and autonomous primitive
invention are deliberately out of scope.

## Quick start

```bash
cd /home/twelve/12
python3 -m twelve.cli serve
# open http://127.0.0.1:8765
```

Or scan from the CLI:

```bash
python3 -m twelve.cli scan
python3 -m twelve.cli versions --limit 10
python3 -m twelve.cli deltas --limit 10
python3 -m twelve.cli deltas --id <delta-id> --json
python3 -m twelve.cli bisect --node <node-id>
python3 -m twelve.cli bisect --delta-score 0.6 --json
python3 -m twelve.cli sandbox-status
python3 -m twelve.cli action stat /proc/self/status
python3 -m twelve.cli action exec "uname -a"
python3 -m twelve.cli action hash README.md
python3 -m twelve.cli action search . --modifier '{"pattern":"Action-Only","ignore_case":true}'
python3 -m twelve.cli ai-status
python3 -m twelve.cli analyze --goal recon --max-hypotheses 8
python3 -m twelve.cli analyze --focus <node-id> --goal privilege --json
python3 -m twelve.cli agent-run --goal recon --max-steps 5
python3 -m twelve.cli brain-status
python3 -m twelve.cli brain-train --epochs 24
python3 -m twelve.cli brain-evolve --generations 3 --population 5
python3 -m twelve.cli brain-evolve --generations 3 --population 5 --architecture --llm-model phi3:latest
python3 -m twelve.cli brain-audit
python3 -m twelve.cli brain-audit --quarantine-on-fail
python3 -m twelve.cli brain-immune
python3 -m twelve.cli brain-immune-status
python3 -m twelve.cli brain-quarantine-list
python3 -m twelve.cli brain-audit-module --module oracle_cost --llm-model phi3:latest
python3 -m twelve.cli brain-evolution-status
python3 -m twelve.cli brain-evolve-modules --candidate oracle_exec_surface
python3 -m twelve.cli brain-evolve-primitives --candidate peek_lines
python3 -m twelve.cli chat "привет"
python3 -m twelve.cli chat
python3 -m twelve.cli chat-accept
python3 -m twelve.cli self-status
python3 -m twelve.cli reflect
python3 -m twelve.cli language-status
python3 -m twelve.cli language-train --epochs 10
python3 -m twelve.cli workspace-write notes/hello.txt --content "hello"
python3 -m twelve.cli workspace-list
python3 -m twelve.cli neural-train --epochs 40
python3 -m twelve.cli neural-status
python3 -m twelve.cli brain-backup --label "checkpoint"
python3 -m twelve.cli brain-restore golden_base
```

Tests:

```bash
python3 -m unittest discover -s tests -v
make bench   # optional: local Ollama comparison, writes tests/benchmark_logs/
```

## What is safe

The sensor is **read-only**:

- `/proc` and `/sys` are read-only sensor roots;
- the project directory is readable;
- writes are only allowed under `.twelve/sandbox/work` and are capped by `max_write_bytes`;
- write targets are resolved through `realpath`, so a symlink cannot escape the scratch root;
- sensitive proc files (`environ`, `mem`, `kcore`, ...) are denied;
- symlinks are resolved before the allow-list check, so a symlink cannot escape the allowed roots;
- reads are capped by size.

Commands run through `bwrap` when available:

- all namespaces are unshared (`--unshare-all`), including network;
- the system is mounted read-only;
- only `.twelve/sandbox/work` is writable;
- capabilities are dropped;
- arbitrary shell execution is disabled; only a small read-only command allow-list is accepted;
- output and execution time are capped.

If `bwrap` is not available, the policy sandbox still works for `read`/`stat`/`list`/`write`,
but `exec` is disabled. The `write` primitive only ever creates or appends UTF-8 text under
`.twelve/sandbox/work`; directories must already exist.

### Built-in primitives

| Primitive | Effect | Boundary |
|---|---|---|
| `read` | bounded UTF-8 sample | allowed roots, denied-list, size cap |
| `stat` | metadata, mode, inode, symlink target | allowed roots |
| `list` | one directory level | allowed roots |
| `exec` | allow-listed command | `bwrap`, no network, read-only system |
| `write` | create/append UTF-8 text | scratch only, size cap, realpath |
| `hash` | SHA-256 fingerprint | allowed roots, `max_hash_bytes` |
| `search` | literal content search | allowed roots, file/match/size caps, no symlink follow |

`hash` and `search` are read-only. `search` skips `.git`, `__pycache__`,
`.twelve`, `node_modules`, binary files and symlinks, and never leaves the
allowed roots.

## Agent workflow

`python3 -m twelve.cli agent-run` (or `POST /api/agent/run`) runs the first
bounded agent-level workflow:

1. use the current OS graph (or rescan);
2. run the static experts + oracle consilium for a goal;
3. select up to N `recommend`/`inspect` hypotheses, de-duplicated by primitive and target;
4. re-check the sandbox policy, then execute each through the normal action budget and audit log;
5. write a Markdown report under `.twelve/sandbox/work/reports/`.

The agent cannot invent primitives, bypass policy, or execute a rejected
hypothesis. Every step remains visible in the action chain and the normal
action log.

## Architecture

```
             ┌──────────────────────────────────┐
             │            Browser UI            │
             │  OS graph / AI model / Brain     │
             └───────────────┬──────────────────┘
                             │ HTTP JSON
             ┌───────────────▼──────────────────┐
             │            server.py             │
             │  /api/scan /api/action /api/brain│
             └───────┬──────────┬──────────┬────┘
                     │          │          │
           ┌─────────▼───┐ ┌────▼──────┐ ┌─▼─────────────┐
           │ builder.py  │ │sandbox.py │ │   brain/      │
           │ graph build │ │policy+bwrap│ │ features      │
           └──────┬──────┘ └─────┬─────┘ │ train/evolve  │
                  │              │       └───────┬───────┘
        ┌─────────▼──────┐       │       ┌───────▼────────┐
        │  sensors.py    │       │       │ .twelve/brain  │
        │ /proc /sys /fs │       │       │ backups/events │
        └────────────────┘       │       └────────────────┘
                                 │
                        ┌────────▼────────┐
                        │ .twelve/sandbox │
                        │ snapshots/logs  │
                        └─────────────────┘
```

## Graph model

Nodes have a stable hashed ID, a kind, a human-readable label, and a JSON
`features` dict. Edges are typed and also carry features.

Node kinds: `host`, `process`, `file`, `dir`, `socket`, `mount`, `user`.

Edge kinds: `parent_of`, `has_fd`, `runs_as`, `contains`, `mounted_at`,
`has_mount`, `has_user`, `symlink_to`, `connects_to`.

The stable ID is derived from semantic identity, not the display label:
a process uses `pid + starttime` (PID reuse safe), a file uses its path,
a socket uses its inode.

### Graph deltas and the version chain

Every scan is compared with the previous graph using stable IDs. `delta.py`
records semantic transitions: added/removed nodes and edges, changed node
fields grouped as security/owner/capability/content/lifecycle, churn counts,
a significance score and compact highlights. Resource noise (`last_seen`,
RSS, thread counts) is ignored. Deltas are persisted under `.twelve/deltas/`
with bounded retention.

Each scan increments a graph version. The chain links `version`,
`parent_snapshot`, `from_snapshot` and `to_snapshot`, and is exposed as
`GET /api/versions`, `GET /api/deltas`, `GET /api/deltas/<id>`,
`python3 -m twelve.cli versions` and `python3 -m twelve.cli deltas`. The OS UI
shows the version timeline; clicking a version re-applies its highlights to
the current graph.

`bisect.py` binary-searches the retained chain for the first version where a
semantic predicate becomes true: a node/edge appears, a field changes, a delta
score crosses a threshold, or a delta becomes significant. For short chains it
also verifies monotonicity and falls back to a linear scan when the history is
not monotonic. Brain backups can be bisected the same way by metric
(`efficiency`, `accuracy`, `blind_accuracy`, `loss`, `params`, …). Bisection is
read-only. CLI: `python3 -m twelve.cli bisect --node <id>`,
`--absent`, `--edge <id>`, `--field <name> --op eq --value <v>`,
`--delta-score <x>`, `--significant`, or `--mode brain --below <x>`.
API: `POST /api/bisect`. The node panel has a `Bisect presence` button that
shows the first version containing the selected node.

Real transitions are appended to the training split as `graph_delta` samples
in chronological order. Each sample carries both the current transition shape
and history features: previous score/significance, significant rate, score
mean/max, churn mean/trend, idle streak, previous add/remove/change counts,
node recurrence and kind overlap. This teaches the agent the shape of a
meaningful change sequence, not just a single snapshot. Delta samples stay out
of the seed-separated blind holdout.

## Static AI layer

The model is versioned `static-0.3`. It routes graph nodes to experts, asks the
experts for action hypotheses, and lets the oracle consilium score every
hypothesis before anything runs.

- **Router (`Thalamus`)** — activates experts by focus node kind and goal.
- **Experts** — `privilege_recon`, `process_recon`, `net_recon`, `fs_recon`,
  `mount_recon`, `system_recon`, plus the architecture module
  `hardening_recon` when its neural head is active. Each proposes
  `read`/`stat`/`list`/`exec`/`write`/`hash`/`search`; writes are always
  confined to the scratch root.
- **Oracles** — `oracle_applicability`, `oracle_exit`, `oracle_delta`,
  `oracle_similarity`, `oracle_chain`, plus the architecture modules
  `oracle_cost` and `oracle_delta_activity` when active. Applicability applies
  the same sandbox policy as the executor, so a hypothesis outside the allowed
  roots scores `0.0` and is rejected. `oracle_delta_activity` scores targets
  touched by the latest persisted transition.
- **Architecture registry** — static experts/oracles follow the active neural
  head set. Restoring Golden Base deactivates architectural modules
  immediately; accepting a module activates it without a restart.
- **Consilium** — aggregates oracle `score` + `confidence`, then combines them
  into `score`, `uncertainty`, `agreement` and a verdict:
  `recommend`, `inspect`, `low_value` or `reject`.

Goals: `recon`, `privilege`, `network`, `defense`. Without a focus node all
experts run; with a focus, only experts whose `handles` match the node kind run,
plus `system_recon`.

The UI has an **AI Model** tab with a module graph (router, consilium, experts,
oracles), expert/oracle metrics, consilium meters, the hypothesis list and a
per-hypothesis oracle breakdown. A hypothesis can be executed as a normal
sandboxed primitive, and its target can be focused in the OS graph. Expert and
oracle module details also show their neural head activation, bias, accuracy and
top incoming weights.

## Neural brain

The brain lives in `twelve/brain/` and is versioned `neural-0.4`.

```
94 input features (52 Golden Base + 6 primitive + 36 delta/history)
        │
        ▼
20 mutable tanh neurons          ← add/prune neurons, prune connections
        │
        ├── 6 base expert value heads
        ├── 5 base oracle heads
        └── architecture heads      ← oracle_cost, expert_hardening_recon,
                                        oracle_delta_activity
```

- **Versioned stem** — `features.py` maps `(action, target, modifier, goal,
  filesystem state)` into 94 features. The first 52 indices are byte-for-byte
  identical to Golden Base; new primitive, delta and history features are
  appended. Training a Golden Base clone appends zero columns and records an
  `extend_features` mutation, so no old index is ever reinterpreted.
- **Mutable hidden layer** — neurons and their incoming/outgoing weights are
  evolved. The API exposes every weight for inspection.
- **Heads** — expert value heads (`expert_*`) and oracle heads
  (`oracle_applicability`, `oracle_exit`, `oracle_delta`,
  `oracle_similarity`, `oracle_chain`). Architectural modules add one head
  each and are serialized with the backup.
- **Curriculum** — `dataset.py` builds a deterministic sandbox curriculum:
  reads, stats, lists, writes, append, missing parents, read-only files,
  symlink escapes, size limits, allow-listed and denied exec, `/proc` reads,
  project files, `hash`/`search`, synthetic socket/mount/user anchors, **real
  bwrap exec observations**, `hash`/`search` observations, recent logged
  real actions and the persisted **graph version chain**. It runs each scenario
  for all four goals and records real sandbox outcomes. The blind split never
  includes real logs, real exec samples or graph deltas, so the holdout stays
  seed-separated.
- **Splits** — train/validation come from one deterministic dataset; the blind
  holdout is generated from a separate seed and is never used for gradient
  updates or candidate selection. It is only used for acceptance and audit.
- **Training** — dependency-free mini-batch SGD with momentum and weight decay,
  early restoration of the best validation checkpoint.
- **Evolution** — each generation compares a control, weight mutations, stronger
  weight mutations and structural candidates (add neuron, prune neuron, prune
  connections). A candidate is accepted if blind efficiency improves
  (`> 0.001`), if it is a structural compaction within a small tolerance, or
  if it is an architecture module within `0.02`. The semantic audit is recorded
  as advisory evidence; the deterministic gates decide.
- **Architectural evolution** — the module registry
  (`twelve/architecture.py`) contains reviewed base modules and persisted
  evolved modules. An accepted module adds one static expert/oracle and one
  neural head, and is recorded in the backup's `architecture` field.
- **Module foundry** — `twelve/evolution.py` promotes new oracle/expert modules
  only after deterministic gates: identifier shape, no base-head collision,
  bounded template params, a valid supervision rule and a literal, auditable
  source file of the declared class attributes. The runtime object is built
  from the reviewed `EvolvedOracle`/`EvolvedExpert` base, so a generated module
  cannot add imports, I/O or arbitrary code. Promotion registers the static
  module immediately; its neural head waits for the next architecture
  evolution. `brain-evolve-modules` and the Brain UI Foundry panel expose this.
- **Primitive foundry** — `twelve/primitives.py` promotes new read-only
  primitives from reviewed templates (`lines`, `tree`, `find`, `digest`,
  `stat_batch`, `search_count`). Every candidate is validated, passed through
  `policy_check` and executed once against a bounded workspace slice before
  promotion. A promoted primitive appends one `action:<name>` feature at the
  end of the stem; indices `0..51` never move. The base primitives are
  immutable. `brain-evolve-primitives` and the Foundry panel expose this.
- **Semantic audit** — a two-stage LLM audit. Stage 1 gets only the module and
  the real architecture, and must restate the concrete concept, name real
  existing heads it is distinct from, and give different positive and negative
  examples. Stage 2 gets that explanation plus real sample evidence and must
  judge learnability, safety, redundancy, usefulness and confidence. The
  merged response is machine-checked: bare `{"useful": true}`, an unrelated
  summary, invented head names, identical examples or a low score reject the
  candidate. The audit sees real sample evidence, the current head set, the
  module registry, dataset sizes, the graph version chain and the immutable
  invariants. `brain-audit-module` runs the same audit standalone. The LLM is
  an auditor, not a runtime controller; deterministic gates still decide.
- **Efficiency** — `0.4 × validation accuracy + 0.4 × blind accuracy +
  0.1 × (1 − validation loss) + 0.1 × (1 − blind loss)`, plus per-head
  accuracy/loss/Brier/calibration.

### Backups and the Golden Base

- `.twelve/brain/backups/*.json` are immutable full snapshots: topology, all
  weights, per-head metrics, training history, mutations, provenance and parent.
- `.twelve/brain/current.json` is a pointer copy of the active snapshot.
- `golden_base` is created from the initial architecture and is never evolved.
  It is protected by the store and can always be restored.
- Manual backups, training runs and accepted evolution steps each create a new
  snapshot. The UI lists every checkpoint with its efficiency, blind accuracy,
  hidden size and parameter count.
- `events.jsonl` records the agent action chain: init, train, evolve,
  `llm_audit`, audit, backup and restore. The UI combines it with the sandbox
  action log.
- Architectural backups carry `architecture.version`, active module IDs and the
  full head list, so old and new lineages remain loadable.
- `audit` runs the blind holdout on the current brain and the Golden Base and
  checks: not below golden, applicability ≥ 0.7, calibration ≤ 0.3 and
  efficiency ≥ 0.45.

### Quarantine and the immune protocol

- A failed blind audit can fork the current line instead of deleting it.
  `brain-immune` runs the audit, classifies the failure (`bad_mutation`,
  `bad_direction`, `bad_evaluator`, `bad_curriculum`, `bad_data_channel`,
  `anomaly`) and, on failure, archives the line and rolls the pointer back to
  the last line that passed bisection (or an explicit `--restore-to`, else
  `golden_base`).
- `.twelve/brain/quarantine/*.json` stores the immutable failure record:
  category, reason, source, metrics, mutations, provenance and a compact
  negative example for a future meta-controller. The full rejected payload is
  kept under `quarantine/payloads/`, so the line survives backup rotation.
- Quarantined backups are protected from the 80-checkpoint trim.
  `brain-quarantine-list` shows archived lines and their negative examples.
- Quarantine is deterministic and never asks the LLM. `brain-audit
  --quarantine-on-fail` performs the same rollback after a manual audit; the
  default audit stays read-only.
- API: `GET/POST /api/brain/quarantine`, `GET/POST /api/brain/immune`. The
  Brain UI lists quarantined lines and has an `Immune check` button.

### Module and primitive foundry

- `brain-evolution-status` (and `GET /api/brain/evolution`) lists reviewed
  candidates, validation gates, persisted versions and the currently registered
  evolved code modules/primitives.
- `brain-evolve-modules --candidate <id>` or `--all` runs the deterministic
  module audit. A valid module is materialised as `.twelve/evolution/modules/
  <id>/module.py` plus a versioned JSON record and registered in the
  process-wide module registry used by `twelve/architecture.py`. The LLM
  semantic audit is advisory and recorded,
  not a runtime controller. Use `brain-evolve` with `--architecture` to add the
  module's neural head to the brain.
- `brain-evolve-primitives --candidate <action>` or `--all` validates the
  template params, runs `policy_check`, executes one bounded probe, and only
  then persists `.twelve/evolution/primitives/<action>/primitive.py` and the
  version record. The new action is immediately usable through
  `Sandbox`/`ActionExecutor` and appends one feature to the versioned stem.
- Both foundries are deterministic and append-only. They never execute
  generated source, never widen the sandbox policy and never mutate the Golden
  Base or the original feature indices.

## Self-learning: dialogue, self-model, workspace

- **Dialogue without a tokenizer** — `twelve/language.py` is a small
  character-level network (multi-order context hashing → tanh → character
  softmax). It reads raw characters and predicts the next one, so there is no
  tokenizer and no external vocabulary. It is intentionally ungrammatical.
- **Closed loop** — every human message is real teacher text and trains the
  model online. A teacher (local Ollama) is asked only when the model does not
  understand; its answer is external teacher data. An unaccepted self-reply is
  **never** trained on. `chat-accept` marks a reply as human-vetted, and only
  then does it become a training pair. This is the practical anti-incest guard.
- **Self-model** — `twelve/self_model.py` stores a bounded identity: values,
  goals, boundaries, dialogue counters, measured competence and a deterministic
  reflection narrative built from real evidence (brain metrics, graph stats,
  recent actions, workspace files). The dialogue model uses it as context.
  It is not a hidden controller: it cannot execute or widen the sandbox. The
  server reflects automatically every `TWELVE_SELF_REFLECT_EVERY` turns (5 by
  default) and on demand via `reflect`/`POST /api/self/reflect`.
- **Isolated writable workspace** — `.twelve/workspace` is a persistent,
  isolated writable root. Agent reports are written there, and
  `workspace-write`/`POST /api/workspace` operate only inside it. Escapes via
  `..`, absolute paths or symlinks are rejected by realpath checks.
- **Neural layer** — `twelve/ai/neural.py` trains a tiny applicability scorer
  on real sandbox outcomes. It is persisted only when the deterministic blind
  gate passes (both classes, at least 0.65 accuracy), and then appears as
  `oracle_neural_applicability` and the bounded read-only `neural_recon`
  expert. The deterministic rules remain in place; the neural signal is added
  gradually and can be retrained without touching the brain.

## Benchmark: brain vs local LLM

`tests/benchmark_vs_llm.py` (also `make bench`) asks the trained `oracle_exit`
head and a warm local Ollama model the same question on the same stratified
blind samples: *will this sandbox primitive succeed?* Both sides receive the
same policy and the same per-sample target facts. The brain is a 1.5k-parameter
specialist trained on the curriculum + real observations; the LLM is a general
zero-shot model. Model load time is excluded. Logs are in
`tests/benchmark_logs/`.

Tiny clean run: 3 stratified blind scenarios, one local model, version-chain
agent `brain_manual_20261210T205305_713` (18 hidden, 1976 params, architecture
`oracle_cost + expert_hardening_recon + oracle_delta_activity`). Log:
`tests/benchmark_logs/bench_20261210T235310.md`.

| System | Accuracy | Balanced acc. | Mean latency | Speedup vs LLM |
| --- | ---: | ---: | ---: | ---: |
| Twelve brain (full blind, 204) | 1.0000 | 1.0000 | 212.7 µs e2e / 74.4 µs forward | — |
| Twelve brain (3-sample subset) | 1.0000 | 1.0000 | 212.7 µs e2e | — |
| `phi3:latest` (3 samples) | 0.6667 | 0.5000 | 3085.5 ms | 14,506× |

Three samples are a smoke test, not a statistical claim. The full blind column
is measured on all 204 holdout samples. The LLM is not used at runtime by
Twelve; this is a speed/specialization measurement, not a claim that a tiny
world model replaces a general LLM.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | sandbox + graph status |
| POST | `/api/scan` | build a new graph |
| GET | `/api/graph` | current graph |
| GET | `/api/node/<id>` | node + neighbors |
| POST | `/api/snapshot` | persist current graph |
| GET | `/api/snapshots` | list snapshots |
| GET | `/api/snapshots/<id>` | load snapshot |
| POST | `/api/action` | safe primitive: `read`, `stat`, `list`, `exec`, `write`, `hash`, `search` |
| GET | `/api/log` | recent action log |
| GET | `/api/ai/status` | static AI snapshot summary |
| GET | `/api/ai/model` | module graph, experts, oracles, last hypotheses |
| GET | `/api/ai/snapshot` | full persisted AI snapshot |
| POST | `/api/ai/analyze` | run experts + consilium (`goal`, `focus_node_id`, `max_hypotheses`) |
| POST | `/api/agent/run` | bounded agent workflow (`goal`, `max_steps`, `focus_node_id`, `rescan`) |
| GET | `/api/brain/status` | current brain, Golden Base, metrics and counters |
| GET | `/api/brain/model` | full model view: feature groups, neurons, heads, backups, events |
| GET | `/api/brain/backups` | backup list + event chain |
| POST | `/api/brain/train` | train (`epochs`, `lr`, `seed`, `limit`, `label`) |
| POST | `/api/brain/evolve` | evolve (`generations`, `population`, `structural`, `architecture`, `llm_model`, `epochs_per_candidate`) |
| POST | `/api/brain/audit` | run the blind holdout protocol (`quarantine_on_fail`, `restore_to`) |
| GET | `/api/brain/quarantine` | list quarantined lines and negative examples |
| POST | `/api/brain/quarantine` | archive a line (`backup_id`, `reason`, `category`, `restore_to`) |
| GET | `/api/brain/immune` | three-tier immune dashboard + quarantine state |
| POST | `/api/brain/immune` | blind audit → quarantine → rollback on failure (`dry_run`) |
| POST | `/api/brain/audit-module` | semantic LLM audit for one module (`module`, `llm_model`, `seed`, `limit`) |
| GET | `/api/brain/evolution` | module/primitive foundry status and candidates |
| POST | `/api/brain/evolve-modules` | deterministic module promotion (`candidates`, `all`, `llm_model`) |
| POST | `/api/brain/evolve-primitives` | sandbox-probed primitive promotion (`candidates`, `all`) |
| POST | `/api/chat` | one dialogue turn (`message`, `learn`, `teach`, `seed`) |
| GET | `/api/chat/history` | recent dialogue turns (`limit`) |
| POST | `/api/chat/accept` | accept and learn the last bot reply |
| GET | `/api/self` | shared self-model |
| POST | `/api/self/reflect` | deterministic reflection from real evidence |
| GET | `/api/language` | character dialogue model status |
| GET | `/api/workspace` | isolated writable workspace listing |
| POST | `/api/workspace` | write inside the isolated workspace (`path`, `content`, `append`) |
| GET | `/api/ai/neural` | neural applicability scorer status |
| POST | `/api/ai/neural/train` | train the neural applicability scorer (`seed`, `limit`, `epochs`) |
| POST | `/api/bisect` | graph/brain bisection (`mode`, `target` or `metric`/`direction`/`threshold`) |
| POST | `/api/brain/backup` | create a manual immutable backup (`label`) |
| POST | `/api/brain/restore` | restore a backup (`backup_id`), including `golden_base` |

Example:

```bash
curl -s -X POST http://127.0.0.1:8765/api/scan \
  -H 'content-type: application/json' \
  -d '{"include_proc":true,"include_fs":true}' | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8765/api/action \
  -H 'content-type: application/json' \
  -d '{"action":"stat","target":"/proc/self/status"}' | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8765/api/ai/analyze \
  -H 'content-type: application/json' \
  -d '{"goal":"recon","max_hypotheses":8}' | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8765/api/brain/backup \
  -H 'content-type: application/json' \
  -d '{"label":"before evolution"}' | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8765/api/brain/evolve \
  -H 'content-type: application/json' \
  -d '{"generations":3,"population":5,"structural":true}' | python3 -m json.tool
```

## Deliberate Phase 2 limitations

- The safety AI is still static and rule-based; neural outputs are advisory.
- One static AI snapshot (`.twelve/ai/current.json`); AI registry history is not versioned.
- The brain evolves weights, hidden neurons and reviewed architecture modules.
  The original 52 feature indices remain immutable; new primitive features are
  appended. Evolved modules and primitives are declarative and audited; the
  generated source is never imported or executed at runtime.
- System evolution, neurogenesis, instincts, reflection and the “!?” bridge
  (section 9) are intentionally not implemented.
- An external local LLM is used only as an offline usefulness auditor for
  architecture candidates. Its verdict is advisory evidence; the blind
  protocol and the foundry gates are local and deterministic, and the LLM never
  controls runtime actions.
- The graph is a snapshot, not yet an incremental delta stream.
- The dialogue model is deliberately small and ungrammatical; it is a learning
  loop, not a polished chatbot. It never trains on an unaccepted self-reply.
- The self-model and reflection are auditable context, not a controller.
- The writable surface is the isolated workspace plus the sandbox scratch root;
  everything else remains read-only.
- The router/executor action space is
  `read/stat/list/exec-allowlisted/write-scratch-and-workspace/hash/search` plus any promoted,
  sandbox-probed read-only primitive.
- No full OverlayFS root; `bwrap` is the kernel sandbox backend.
- `/sys` scanning is optional because it can be large.
- The UI caps visible graph nodes for responsiveness.

## Next phases (from the concept)

1. Motor bridge: action IDs, target node IDs, modifiers, delta graph.
2. Delta versioning (bisection and brain-lineage quarantine implemented).
3. External oracle/LLM audit behind the blind protocol (not required now).
4. Neurogenesis and the data channel — explicitly deferred, together with
   section 9 (“!?”), instincts and reflection.
