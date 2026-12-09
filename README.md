# Двенадцать — Phase 2: OS Graph + Static AI + Neural Brain

Phase 2 implementation of the **Action-Only OS Engine** concept.

The safety layer is still a deterministic expert system. A real, mutable neural
network now sits next to it and learns a world model of sandbox primitives:

- a read-only sensor that turns real Linux data (`/proc`, `/sys`, filesystem) into a graph;
- a stable graph model with normalized node features and typed edges;
- a sandboxed action executor (`bwrap`) with a read-only policy and a bounded writable scratch dir;
- a **static expert system** (six experts) + **oracle consilium** (five oracles);
- a **neural brain** with a fixed 52-feature stem, a mutable hidden layer and 11 heads;
- a sandbox curriculum, training loop, blind holdout, backups, weight evolution and structural evolution;
- a small HTTP API and CLI;
- a browser UI with three views: the OS graph, the AI model graph and **Brain & Evolution**.

The neural layer is advisory. It never overrides the sandbox policy or the
oracle verdicts. Training, backup/restore, evolution and blind audits are fully
local and dependency-free. Section 9 (“!?”), instincts/reflection bridges and
the third evolution stage (neurogenesis) are deliberately out of scope.

## Quick start

```bash
cd /home/twelve/12
python3 -m twelve.cli serve
# open http://127.0.0.1:8765
```

Or scan from the CLI:

```bash
python3 -m twelve.cli scan
python3 -m twelve.cli sandbox-status
python3 -m twelve.cli action stat /proc/self/status
python3 -m twelve.cli action exec "uname -a"
python3 -m twelve.cli ai-status
python3 -m twelve.cli analyze --goal recon --max-hypotheses 8
python3 -m twelve.cli analyze --focus <node-id> --goal privilege --json
python3 -m twelve.cli brain-status
python3 -m twelve.cli brain-train --epochs 24
python3 -m twelve.cli brain-evolve --generations 3 --population 5
python3 -m twelve.cli brain-audit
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

## Static AI layer

The model is versioned `static-0.2`. It routes graph nodes to experts, asks the
experts for action hypotheses, and lets the oracle consilium score every
hypothesis before anything runs.

- **Router (`Thalamus`)** — activates experts by focus node kind and goal.
- **Experts** — `privilege_recon`, `process_recon`, `net_recon`, `fs_recon`,
  `mount_recon`, `system_recon`. Each proposes `read`/`stat`/`list`/`exec`/`write`;
  the write hypothesis is always confined to the scratch root.
- **Oracles** — `oracle_applicability`, `oracle_exit`, `oracle_delta`,
  `oracle_similarity`, `oracle_chain`. Applicability applies the same sandbox
  policy as the executor, so a hypothesis outside the allowed roots scores
  `0.0` and is rejected.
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

The brain lives in `twelve/brain/` and is versioned `neural-0.1`.

```
52 fixed input features
        │
        ▼
20 mutable tanh neurons          ← add/prune neurons, prune connections
        │
        ├── 6 expert value heads
        └── 5 oracle heads
```

- **Immutable stem** — `features.py` maps `(action, target, modifier, goal,
  filesystem state)` into 52 stable features. Evolution cannot reinterpret an
  index.
- **Mutable hidden layer** — neurons and their incoming/outgoing weights are
  evolved. The API exposes every weight for inspection.
- **Heads** — expert value heads (`expert_*`) and oracle heads
  (`oracle_applicability`, `oracle_exit`, `oracle_delta`,
  `oracle_similarity`, `oracle_chain`).
- **Curriculum** — `dataset.py` builds a deterministic sandbox curriculum:
  reads, stats, lists, writes, append, missing parents, read-only files,
  symlink escapes, size limits, allow-listed and denied exec, `/proc` reads,
  project files and synthetic socket/mount/user anchors. It runs each scenario
  for all four goals and records real sandbox outcomes.
- **Splits** — train/validation come from one deterministic dataset; the blind
  holdout is generated from a separate seed and is never used for gradient
  updates or candidate selection. It is only used for acceptance and audit.
- **Training** — dependency-free mini-batch SGD with momentum and weight decay,
  early restoration of the best validation checkpoint.
- **Evolution** — each generation compares a control, weight mutations, stronger
  weight mutations and structural candidates (add neuron, prune neuron, prune
  connections). A candidate is accepted only if blind efficiency improves
  (`> 0.001`) or it is a structural compaction within a small tolerance.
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
- `events.jsonl` records the agent action chain: init, train, evolve, audit,
  backup and restore. The UI combines it with the sandbox action log.
- `audit` runs the blind holdout on the current brain and the Golden Base and
  checks: not below golden, applicability ≥ 0.7, calibration ≤ 0.3 and
  efficiency ≥ 0.45.

## Benchmark: brain vs local LLM

`tests/benchmark_vs_llm.py` (also `make bench`) asks the trained `oracle_exit`
head and a warm local Ollama model the same question on the same stratified
blind samples: *will this sandbox primitive succeed?* Both sides receive the
same policy and the same per-sample target facts. The brain is a 1.3k-parameter
specialist trained on the curriculum; the LLM is a general zero-shot model.
Model load time is excluded. Logs are in `tests/benchmark_logs/`.

<!-- BENCH_TABLE -->

The LLM is not used at runtime by Twelve. This is a speed/specialization
measurement, not a claim that a tiny world model replaces a general LLM.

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
| POST | `/api/action` | safe primitive: `read`, `stat`, `list`, `exec`, `write` |
| GET | `/api/log` | recent action log |
| GET | `/api/ai/status` | static AI snapshot summary |
| GET | `/api/ai/model` | module graph, experts, oracles, last hypotheses |
| GET | `/api/ai/snapshot` | full persisted AI snapshot |
| POST | `/api/ai/analyze` | run experts + consilium (`goal`, `focus_node_id`, `max_hypotheses`) |
| GET | `/api/brain/status` | current brain, Golden Base, metrics and counters |
| GET | `/api/brain/model` | full model view: feature groups, neurons, heads, backups, events |
| GET | `/api/brain/backups` | backup list + event chain |
| POST | `/api/brain/train` | train (`epochs`, `lr`, `seed`, `limit`, `label`) |
| POST | `/api/brain/evolve` | evolve (`generations`, `population`, `structural`, `epochs_per_candidate`) |
| POST | `/api/brain/audit` | run the blind holdout protocol |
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
- The brain evolves weights and hidden neurons only. The feature stem, head IDs and
  the number of experts are fixed.
- System evolution, neurogenesis, instincts, reflection and the “!?” bridge
  (section 9) are intentionally not implemented.
- No external LLM is used yet; the blind protocol is local and deterministic.
- The graph is a snapshot, not yet an incremental delta stream.
- The router/executor action space is `read/stat/list/exec-allowlisted/write-scratch`.
- No full OverlayFS root; `bwrap` is the kernel sandbox backend.
- `/sys` scanning is optional because it can be large.
- The UI caps visible graph nodes for responsiveness.

## Next phases (from the concept)

1. Motor bridge: action IDs, target node IDs, modifiers, delta graph.
2. Delta versioning, bisection and quarantine.
3. External oracle/LLM audit behind the blind protocol (not required now).
4. Neurogenesis and the data channel — explicitly deferred, together with
   section 9 (“!?”), instincts and reflection.
