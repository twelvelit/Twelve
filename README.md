# Двенадцать — Phase 1: OS Graph Skeleton

Phase 1 implementation of the **Action-Only OS Engine** concept.

This is deliberately *not* the learning system yet. It is the skeleton:

- a read-only sensor that turns real Linux data (`/proc`, `/sys`, filesystem) into a graph;
- a stable graph model with normalized node features and typed edges;
- a sandboxed action executor (`bwrap`) with a read-only policy and a writable scratch dir;
- a small HTTP API;
- a browser UI with a force-directed graph, node inspector, scan/snapshot buttons and a safe action console.

Training, oracle consilium, LoRA mutations and the immune system are intentionally out of scope for this phase.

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

Example:

```bash
curl -s -X POST http://127.0.0.1:8765/api/scan \
  -H 'content-type: application/json' \
  -d '{"include_proc":true,"include_fs":true}' | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8765/api/action \
  -H 'content-type: application/json' \
  -d '{"action":"stat","target":"/proc/self/status"}' | python3 -m json.tool
```

## Deliberate Phase 1 limitations

- No learning, no oracles, no mutation engine.
- The graph is a snapshot, not yet an incremental delta stream.
- The router/executor action space is only `read/stat/list/exec-allowlisted`.
- No full OverlayFS root; `bwrap` is the kernel sandbox backend.
- `/sys` scanning is optional because it can be large.
- The UI caps visible nodes for responsiveness.

## Next phases (from the concept)

1. Motor bridge: action IDs, target node IDs, modifiers, delta graph.
2. Oracle consilium: exit code, graph delta, applicability heads.
3. Golden fund + blind protocol + LLM audit (Ollama later).
4. Delta versioning, bisection, quarantine.
5. Neurogenesis and the data channel.
