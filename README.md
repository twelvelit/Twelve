# Двенадцать — Phase 1: OS Graph + Static AI Layer

Phase 1 implementation of the **Action-Only OS Engine** concept.

This is deliberately *not* a trained model yet. It is the skeleton plus a
static expert system:

- a read-only sensor that turns real Linux data (`/proc`, `/sys`, filesystem) into a graph;
- a stable graph model with normalized node features and typed edges;
- a sandboxed action executor (`bwrap`) with a read-only policy and a writable scratch dir;
- a **static expert system** (six experts) + **oracle consilium** (five oracles);
- a small HTTP API and CLI;
- a browser UI with two views: the OS graph and the AI model graph.

The AI layer is rule-based and deterministic. It has no learned weights, no
training loop and no backup history: one snapshot lives at
`.twelve/ai/current.json`. LoRA mutations, the golden fund/Ollama audit and the
immune system remain out of scope.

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
```

Tests:

```bash
python3 -m unittest discover -s tests -v
```

## What is safe

The sensor is **read-only**:

- `/proc` and `/sys` are read-only sensor roots;
- the project directory is readable;
- writes are only allowed under `.twelve/sandbox/work`;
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

If `bwrap` is not available, the policy sandbox still works for `read`/`stat`/`list`, but `exec` is disabled.

## Architecture

```
             ┌──────────────────────────────┐
             │        Browser UI            │
             │  graph / inspector / console │
             └──────────────┬───────────────┘
                            │ HTTP JSON
             ┌──────────────▼───────────────┐
             │          server.py           │
             │  /api/scan /api/action ...   │
             └───────┬──────────────┬───────┘
                     │              │
          ┌──────────▼───┐   ┌──────▼────────┐
          │  builder.py  │   │  sandbox.py   │
          │ graph builder│   │ policy+bwrap  │
          └──────┬───────┘   └──────┬────────┘
                 │                  │
        ┌────────▼────────┐  ┌──────▼─────────┐
        │   sensors.py    │  │  .twelve/...   │
        │ /proc /sys /fs  │  │ snapshots/logs │
        └─────────────────┘  └────────────────┘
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
  `mount_recon`, `system_recon`. Each only proposes `read`/`stat`/`list`/`exec`.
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
sandboxed primitive, and its target can be focused in the OS graph.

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
| POST | `/api/action` | safe primitive: `read`, `stat`, `list`, `exec` |
| GET | `/api/log` | recent action log |
| GET | `/api/ai/status` | static AI snapshot summary |
| GET | `/api/ai/model` | module graph, experts, oracles, last hypotheses |
| GET | `/api/ai/snapshot` | full persisted AI snapshot |
| POST | `/api/ai/analyze` | run experts + consilium (`goal`, `focus_node_id`, `max_hypotheses`) |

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
```

## Deliberate Phase 1 limitations

- The AI is static and rule-based: no learned weights, no training loop.
- One AI snapshot (`.twelve/ai/current.json`); no history or versioning.
- The graph is a snapshot, not yet an incremental delta stream.
- The router/executor action space is only `read/stat/list/exec-allowlisted`.
- No full OverlayFS root; `bwrap` is the kernel sandbox backend.
- `/sys` scanning is optional because it can be large.
- The UI caps visible nodes for responsiveness.

## Next phases (from the concept)

1. Motor bridge: action IDs, target node IDs, modifiers, delta graph.
2. Learned oracle heads on top of the current static consilium.
3. Golden fund + blind protocol + LLM audit (Ollama later).
4. Delta versioning, bisection, quarantine.
5. Neurogenesis and the data channel.
