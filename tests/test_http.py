from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from twelve.config import Settings
from twelve.server import make_server
from twelve import primitives
from twelve.architecture import reset_registry


class HttpTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime = Path.cwd() / ".twelve"
        runtime.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="twelve-http-", dir=runtime))
        base = Settings()
        self.settings = replace(
            base,
            project_root=self.root,
            runtime_dir=self.root / ".twelve",
            snapshot_dir=self.root / ".twelve" / "snapshots",
            delta_dir=self.root / ".twelve" / "deltas",
            log_dir=self.root / ".twelve" / "logs",
            sandbox_work=self.root / ".twelve" / "sandbox" / "work",
            brain_dir=self.root / ".twelve" / "brain",
            workspace_dir=self.root / ".twelve" / "workspace",
            chat_dir=self.root / ".twelve" / "chat",
            self_dir=self.root / ".twelve" / "self",
            language_dir=self.root / ".twelve" / "language",
            neural_dir=self.root / ".twelve" / "neural",
            allowed_roots=(self.root,),
            fs_roots=(self.root,),
            host="127.0.0.1",
            port=0,
            enable_llm_audit=False,
            enable_dialogue_teacher=False,
            language_warmup_epochs=1,
            language_hidden=8,
            language_buckets=16,
            language_topic_dim=8,
            language_lr=0.06,
            language_confidence=0.05,
            language_max_reply=60,
            self_reflect_every=1,
        )
        self.settings.ensure_dirs()
        (self.root / "hello.txt").write_text("hello", encoding="utf-8")
        self.addCleanup(primitives.reset_dynamic)
        self.addCleanup(reset_registry)
        self.server, self.app = make_server(self.settings)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.base = f"http://{host}:{port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        shutil.rmtree(self.root, ignore_errors=True)

    def _get(self, path: str) -> tuple[int, bytes, str]:
        with urllib.request.urlopen(self.base + path, timeout=5) as response:
            return response.status, response.read(), response.headers.get("content-type", "")

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def test_static_and_status(self) -> None:
        status, body, content_type = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"<canvas", body)
        self.assertIn("text/html", content_type)
        status, body, content_type = self._get("/static/app.js")
        self.assertEqual(status, 200)
        self.assertIn(b"KIND_COLORS", body)
        self.assertIn("javascript", content_type)

        status, body, content_type = self._get("/api/status")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertIn("sandbox", payload)

    def test_scan_and_action_over_http(self) -> None:
        status, payload = self._post(
            "/api/scan",
            {
                "include_proc": False,
                "include_fs": True,
                "roots": [str(self.root)],
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertGreaterEqual(payload["graph"]["stats"]["nodes"], 2)

        status, payload = self._post(
            "/api/action",
            {
                "action": "stat",
                "target": str(self.root / "hello.txt"),
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(payload["size"], 5)

        status, payload = self._post(
            "/api/action",
            {
                "action": "write",
                "target": "http-note.txt",
                "modifier": {"content": "hello write\n"},
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(payload["bytes"], 12)
        self.assertTrue((self.settings.sandbox_work / "http-note.txt").exists())

    def test_hash_search_and_agent_endpoints(self) -> None:
        self._post(
            "/api/scan",
            {
                "include_proc": False,
                "include_fs": True,
                "roots": [str(self.root)],
            },
        )
        status, payload = self._post(
            "/api/action",
            {"action": "hash", "target": str(self.root / "hello.txt")},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(payload["algorithm"], "sha256")
        self.assertEqual(len(payload["sha256"]), 64)

        status, payload = self._post(
            "/api/action",
            {
                "action": "search",
                "target": str(self.root),
                "modifier": {"pattern": "hello", "ignore_case": True},
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"], payload)
        self.assertGreaterEqual(payload["count"], 1)
        self.assertIn(
            str(self.root / "hello.txt"),
            {match["path"] for match in payload["matches"]},
        )

        status, payload = self._post(
            "/api/agent/run",
            {"goal": "recon", "max_steps": 2},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"], payload)
        self.assertLessEqual(len(payload["steps"]), 2)
        self.assertGreaterEqual(payload["executed"], 1)
        report = Path(payload["report_path"])
        self.assertTrue(report.exists())
        self.assertIn("# Twelve agent report", report.read_text(encoding="utf-8"))

    def test_ai_endpoints(self) -> None:
        self._post(
            "/api/scan",
            {
                "include_proc": False,
                "include_fs": True,
                "roots": [str(self.root)],
            },
        )
        status, body, content_type = self._get("/api/ai/status")
        self.assertEqual(status, 200)
        self.assertIn("application/json", content_type)
        payload = json.loads(body.decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["experts"], 6)
        self.assertEqual(payload["oracles"], 5)

        status, body, _ = self._get("/api/ai/model")
        self.assertEqual(status, 200)
        model = json.loads(body.decode("utf-8"))
        self.assertEqual(model["module_graph"]["stats"]["experts"], 6)
        self.assertIn("nodes", model["module_graph"])

        status, payload = self._post(
            "/api/ai/analyze",
            {"goal": "recon", "max_hypotheses": 6},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertGreater(payload["stats"]["hypotheses"], 0)
        self.assertTrue(payload["hypotheses"])
        self.assertTrue((self.root / ".twelve" / "ai" / "current.json").exists())

        status, body, _ = self._get("/api/ai/snapshot")
        self.assertEqual(status, 200)
        snapshot = json.loads(body.decode("utf-8"))
        self.assertTrue(snapshot["snapshot"]["ok"])

        status, body, _ = self._get("/api/ai/model")
        self.assertEqual(status, 200)
        model = json.loads(body.decode("utf-8"))
        self.assertTrue(model["graph_snapshot_id"].startswith("snap_"))

    def test_delta_endpoints(self) -> None:
        status, payload = self._post(
            "/api/scan",
            {"include_proc": False, "include_fs": True, "roots": [str(self.root)]},
        )
        self.assertEqual(status, 200)
        first = payload["graph"]["last_delta"]
        self.assertTrue(first["initial"])

        (self.root / "new-file.txt").write_text("delta\n", encoding="utf-8")
        status, payload = self._post(
            "/api/scan",
            {"include_proc": False, "include_fs": True, "roots": [str(self.root)]},
        )
        self.assertEqual(status, 200)
        last = payload["graph"]["last_delta"]
        self.assertFalse(last["initial"])
        self.assertNotEqual(last["id"], first["id"])

        status, body, _ = self._get("/api/deltas?limit=10")
        self.assertEqual(status, 200)
        deltas = json.loads(body.decode("utf-8"))
        self.assertTrue(deltas["ok"])
        self.assertGreaterEqual(len(deltas["deltas"]), 2)
        ids = {row["id"] for row in deltas["deltas"]}
        self.assertIn(last["id"], ids)

        status, body, _ = self._get(f"/api/deltas/{last['id']}")
        self.assertEqual(status, 200)
        detail = json.loads(body.decode("utf-8"))["delta"]
        self.assertIn("counts", detail)
        self.assertIn("highlights", detail)
        self.assertGreaterEqual(detail["counts"]["added_nodes"], 1)
        self.assertEqual(detail["version"], 2)

        status, body, _ = self._get("/api/versions?limit=10")
        self.assertEqual(status, 200)
        versions = json.loads(body.decode("utf-8"))
        self.assertTrue(versions["ok"])
        self.assertEqual(versions["version"], 2)
        self.assertEqual([row["version"] for row in versions["versions"]], [1, 2])
        self.assertEqual(versions["versions"][-1]["id"], last["id"])

    def test_bisect_endpoint(self) -> None:
        status, payload = self._post(
            "/api/scan",
            {"include_proc": False, "include_fs": True, "roots": [str(self.root)]},
        )
        self.assertEqual(status, 200)
        (self.root / "bisect-file.txt").write_text("bisect\n", encoding="utf-8")
        status, payload = self._post(
            "/api/scan",
            {"include_proc": False, "include_fs": True, "roots": [str(self.root)]},
        )
        self.assertEqual(status, 200)
        added = payload["graph"]["last_delta"]["added_ids"]
        self.assertTrue(added)
        node_id = added[0]

        status, result = self._post(
            "/api/bisect",
            {"mode": "graph", "target": {"kind": "node", "id": node_id}},
        )
        self.assertEqual(status, 200)
        self.assertTrue(result["ok"])
        self.assertEqual(result["mode"], "graph")
        self.assertEqual(result["first_true"]["version"], 2)

        status, result = self._post(
            "/api/bisect",
            {
                "mode": "brain",
                "metric": "efficiency",
                "direction": "above",
                "threshold": -1,
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(result["ok"])
        self.assertEqual(result["mode"], "brain")
        self.assertEqual(result["first_true"]["id"], "golden_base")

    def test_brain_endpoints(self) -> None:
        status, body, content_type = self._get("/api/brain/status")
        self.assertEqual(status, 200)
        self.assertIn("application/json", content_type)
        brain = json.loads(body.decode("utf-8"))
        self.assertTrue(brain["ok"])
        self.assertEqual(brain["current_id"], "golden_base")
        self.assertGreater(brain["topology"]["hidden"], 0)

        status, body, _ = self._get("/api/brain/model")
        self.assertEqual(status, 200)
        model = json.loads(body.decode("utf-8"))
        self.assertEqual(len(model["heads"]), 11)
        self.assertGreater(len(model["neurons"]), 0)
        self.assertGreater(len(model["input_groups"]), 0)
        self.assertTrue(model["backups"])
        self.assertIn("golden_base", {row["id"] for row in model["backups"]})

        status, payload = self._post(
            "/api/brain/train",
            {"epochs": 1, "limit": 16, "seed": 3},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        trained_id = payload["backup"]["id"]
        self.assertNotEqual(trained_id, "golden_base")

        status, payload = self._post(
            "/api/brain/backup",
            {"label": "HTTP checkpoint"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["backup"]["kind"], "manual")

        status, body, _ = self._get("/api/brain/backups")
        self.assertEqual(status, 200)
        backups = json.loads(body.decode("utf-8"))["backups"]
        self.assertGreaterEqual(len(backups), 3)

        status, payload = self._post(
            "/api/brain/quarantine",
            {
                "backup_id": trained_id,
                "reason": "HTTP quarantine test",
                "category": "bad_mutation",
                "source": "http test",
                "restore_to": "golden_base",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["rolled_back"])
        self.assertEqual(payload["current_id"], "golden_base")
        self.assertEqual(payload["quarantine"]["backup_id"], trained_id)

        status, body, _ = self._get("/api/brain/quarantine?limit=10")
        self.assertEqual(status, 200)
        quarantine = json.loads(body.decode("utf-8"))
        self.assertTrue(quarantine["ok"])
        self.assertEqual(len(quarantine["negative_examples"]), 1)

        status, body, _ = self._get("/api/brain/immune")
        self.assertEqual(status, 200)
        dashboard = json.loads(body.decode("utf-8"))
        self.assertTrue(dashboard["ok"])
        self.assertIn("blind", dashboard["tiers"])
        self.assertEqual(dashboard["quarantine"]["count"], 1)

        status, payload = self._post("/api/brain/immune", {"dry_run": True, "limit": 16})
        self.assertEqual(status, 200)
        self.assertIn(payload["verdict"], {"pass", "fail"})
        self.assertEqual(payload["action"], "none")
        self.assertEqual(payload["current_id"], "golden_base")

        status, payload = self._post(
            "/api/brain/restore",
            {"backup_id": "golden_base"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["backup"]["id"], "golden_base")

        status, payload = self._post("/api/brain/audit", {"limit": 16})
        self.assertEqual(status, 200)
        self.assertIn(payload["verdict"], {"pass", "fail"})
        self.assertIn("criteria", payload)

        status, payload = self._post(
            "/api/brain/audit-module",
            {"module": "oracle_cost", "limit": 16},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["module"]["id"], "oracle_cost")
        self.assertFalse(payload["audit"]["available"])
        self.assertFalse(payload["audit"]["useful"])
        self.assertIn("audit unavailable", payload["audit"]["rejected_by"])

        status, body, content_type = self._get("/static/brain.js")
        self.assertEqual(status, 200)
        self.assertIn(b"twelveBrain", body)
        self.assertIn("javascript", content_type)

    def test_foundry_endpoints(self) -> None:
        status, body, _ = self._get("/api/brain/evolution")
        self.assertEqual(status, 200)
        foundry = json.loads(body.decode("utf-8"))
        self.assertTrue(foundry["ok"])
        self.assertTrue(foundry["modules"]["candidates"])
        self.assertTrue(foundry["primitives"]["candidates"])

        (self.root / "notes.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
        status, payload = self._post(
            "/api/brain/evolve-primitives",
            {"candidates": ["peek_lines"]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["promoted"], ["peek_lines"])
        self.assertIn("peek_lines", payload["available_actions"])
        self.assertTrue(
            (self.settings.runtime_dir / "evolution" / "primitives" / "peek_lines").exists()
        )

        status, payload = self._post(
            "/api/action",
            {"action": "peek_lines", "target": str(self.root / "notes.txt")},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(payload["count"], 3)

        status, payload = self._post(
            "/api/brain/evolve-modules",
            {"candidates": ["oracle_exec_surface"], "limit": 8},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["promoted"], ["oracle_exec_surface"])
        self.assertIn("oracle_exec_surface", payload["registered"][0]["id"])

        status, body, _ = self._get("/api/brain/evolution")
        self.assertEqual(status, 200)
        foundry = json.loads(body.decode("utf-8"))
        registered = {row["action"] for row in foundry["primitives"]["registered"]}
        self.assertIn("peek_lines", registered)
        module_ids = {row["id"] for row in foundry["modules"]["registered"]}
        self.assertIn("oracle_exec_surface", module_ids)

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._post(
                "/api/brain/evolve-primitives",
                {"candidates": ["read"]},
            )
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()

    def test_chat_self_and_workspace_endpoints(self) -> None:
        status, payload = self._post(
            "/api/chat",
            {"message": "привет", "learn": True, "teach": False, "seed": 1},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["reply"].strip())
        self.assertTrue(payload["trained"])
        self.assertTrue(payload["self"]["ok"])
        self.assertGreaterEqual(payload["self"]["reflections"], 1)
        self.assertIn("reflection", payload)

        status, body, _ = self._get("/api/chat/history?limit=10")
        self.assertEqual(status, 200)
        history = json.loads(body.decode("utf-8"))
        self.assertGreaterEqual(len(history["entries"]), 1)

        status, payload = self._post("/api/self/reflect", {})
        self.assertEqual(status, 200)
        self.assertIn("Я — Twelve", payload["narrative"])

        status, body, _ = self._get("/api/self")
        self.assertEqual(status, 200)
        self_model = json.loads(body.decode("utf-8"))
        self.assertGreaterEqual(self_model["reflections"], 1)

        status, payload = self._post(
            "/api/workspace",
            {"path": "notes/hello.txt", "content": "hello\n"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(
            (self.settings.workspace_dir / "notes" / "hello.txt").exists()
        )

        status, body, _ = self._get("/api/workspace")
        self.assertEqual(status, 200)
        workspace = json.loads(body.decode("utf-8"))
        self.assertIn(
            "notes/hello.txt", {row["path"] for row in workspace["files"]}
        )

        with self.assertRaises(urllib.error.HTTPError) as caught:
            self._post("/api/chat", {"message": "   "})
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()

        status, body, _ = self._get("/api/ai/neural")
        self.assertEqual(status, 200)
        neural = json.loads(body.decode("utf-8"))
        self.assertTrue(neural["ok"])

        status, payload = self._post(
            "/api/ai/neural/train",
            {"seed": 5, "limit": 60, "epochs": 20},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertGreater(payload["blind_samples"], 0)


if __name__ == "__main__":
    unittest.main()
