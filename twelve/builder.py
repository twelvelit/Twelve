from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

from .config import Settings
from .model import Graph
from .sensors import FsSensor, ProcSensor


class GraphBuilder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build(
        self,
        *,
        fs_roots: Iterable[str | Path] | None = None,
        include_proc: bool = True,
        include_fs: bool = True,
        include_sys: bool = False,
        max_depth: int | None = None,
        max_entries: int | None = None,
    ) -> Graph:
        started = time.perf_counter()
        roots = self._normalise_roots(fs_roots)
        graph = Graph()
        merged: list[str] = []

        if include_proc:
            proc_graph = ProcSensor(
                proc_root="/proc",
                max_processes=self.settings.proc_max_processes,
            ).scan()
            graph.merge(proc_graph)
            merged.append("proc")

        if include_fs and roots:
            fs_graph = FsSensor(
                roots=roots,
                max_depth=self.settings.fs_max_depth if max_depth is None else max_depth,
                max_entries=self.settings.fs_max_entries if max_entries is None else max_entries,
            ).scan()
            graph.merge(fs_graph)
            merged.append("fs")

        if include_sys:
            sys_root = Path("/sys/class")
            if sys_root.exists():
                sys_graph = FsSensor(
                    roots=(sys_root,),
                    max_depth=min(2, self.settings.fs_max_depth),
                    max_entries=min(500, self.settings.fs_max_entries),
                ).scan()
                graph.merge(sys_graph)
                merged.append("sys")

        graph.prune(self.settings.max_graph_nodes)
        graph.metadata.update(
            {
                "builder": "twelve.phase1",
                "sensor": "composite",
                "sensors": merged,
                "started_at": started,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "merged": merged,
                "fs_roots": [str(root) for root in roots],
                "include_proc": include_proc,
                "include_fs": include_fs,
                "include_sys": include_sys,
                "scanned_at": time.time(),
                "stats": graph.stats(),
            }
        )
        return graph

    def _normalise_roots(self, roots: Iterable[str | Path] | None) -> tuple[Path, ...]:
        if roots is None:
            roots = self.settings.fs_roots
        resolved: list[Path] = []
        for root in roots:
            path = Path(root).expanduser().resolve()
            if path not in resolved:
                resolved.append(path)
        return tuple(resolved)

    def validate_roots(self, roots: Iterable[str | Path]) -> tuple[Path, ...]:
        allowed = tuple(Path(root).expanduser().resolve() for root in self.settings.allowed_roots)
        result: list[Path] = []
        for root in roots:
            path = Path(root).expanduser().resolve()
            if not any(_is_under(path, allowed_root) for allowed_root in allowed):
                raise PermissionError(f"scan root is outside allowed roots: {path}")
            if not path.exists():
                raise FileNotFoundError(f"scan root does not exist: {path}")
            if not path.is_dir():
                raise NotADirectoryError(f"scan root is not a directory: {path}")
            result.append(path)
        return tuple(result)


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
