from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_roots(name: str, default: tuple[Path, ...]) -> tuple[Path, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    roots: list[Path] = []
    for part in raw.split(os.pathsep):
        part = part.strip()
        if part:
            roots.append(Path(part).expanduser().resolve())
    return tuple(roots) or default


@dataclass
class Settings:
    project_root: Path = PROJECT_ROOT
    runtime_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".twelve")
    snapshot_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".twelve" / "snapshots")
    delta_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".twelve" / "deltas")
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".twelve" / "logs")
    sandbox_work: Path = field(default_factory=lambda: PROJECT_ROOT / ".twelve" / "sandbox" / "work")
    brain_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".twelve" / "brain")
    web_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "twelve" / "web")

    host: str = os.environ.get("TWELVE_HOST", "127.0.0.1")
    port: int = _env_int("TWELVE_PORT", 8765)

    allowed_roots: tuple[Path, ...] = field(
        default_factory=lambda: _env_roots(
            "TWELVE_ALLOWED_ROOTS",
            (
                PROJECT_ROOT,
                Path("/proc"),
                Path("/sys"),
            ),
        )
    )
    fs_roots: tuple[Path, ...] = field(
        default_factory=lambda: _env_roots("TWELVE_FS_ROOTS", (PROJECT_ROOT,))
    )

    max_read_bytes: int = _env_int("TWELVE_MAX_READ_BYTES", 1_048_576)
    max_write_bytes: int = _env_int("TWELVE_MAX_WRITE_BYTES", 65_536)
    max_hash_bytes: int = _env_int("TWELVE_MAX_HASH_BYTES", 67_108_864)
    search_max_files: int = _env_int("TWELVE_SEARCH_MAX_FILES", 256)
    search_max_matches: int = _env_int("TWELVE_SEARCH_MAX_MATCHES", 64)
    search_max_file_bytes: int = _env_int("TWELVE_SEARCH_MAX_FILE_BYTES", 262_144)
    brain_seed: int = _env_int("TWELVE_BRAIN_SEED", 12012)
    max_graph_nodes: int = _env_int("TWELVE_MAX_GRAPH_NODES", 2500)
    max_graph_deltas: int = _env_int("TWELVE_MAX_GRAPH_DELTAS", 160)
    fs_max_depth: int = _env_int("TWELVE_FS_MAX_DEPTH", 4)
    fs_max_entries: int = _env_int("TWELVE_FS_MAX_ENTRIES", 1600)
    proc_max_processes: int = _env_int("TWELVE_PROC_MAX_PROCESSES", 700)
    action_budget: int = _env_int("TWELVE_ACTION_BUDGET", 250)
    exec_timeout_seconds: float = float(os.environ.get("TWELVE_EXEC_TIMEOUT", "8"))
    exec_max_output: int = _env_int("TWELVE_EXEC_MAX_OUTPUT", 65536)
    enable_exec: bool = _env_bool("TWELVE_ENABLE_EXEC", True)

    ollama_url: str = os.environ.get("TWELVE_OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.environ.get("TWELVE_OLLAMA_MODEL", "phi3:latest")
    llm_audit_timeout: float = float(os.environ.get("TWELVE_LLM_AUDIT_TIMEOUT", "90"))
    enable_llm_audit: bool = _env_bool("TWELVE_ENABLE_LLM_AUDIT", True)

    def ensure_dirs(self) -> None:
        for path in (
            self.runtime_dir,
            self.snapshot_dir,
            self.delta_dir,
            self.log_dir,
            self.sandbox_work,
            self.brain_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
