from __future__ import annotations

import unittest

from twelve.model import Graph, stable_id


class ModelTests(unittest.TestCase):
    def test_stable_id_is_deterministic_and_keyed(self) -> None:
        a = stable_id("process", "123:456")
        b = stable_id("process", "123:456")
        c = stable_id("process", "123:457")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(a.startswith("pro_"))

    def test_graph_add_merge_and_neighbors(self) -> None:
        graph = Graph({"x": 1})
        a = graph.add_node("host", "h", "host")
        b = graph.add_node("process", "1:2", "bash", {"pid": 1})
        c = graph.add_node("file", "/tmp/x", "x", {"path": "/tmp/x"})
        graph.add_edge(a.id, b.id, "has_process")
        graph.add_edge(b.id, c.id, "has_fd", {"fd": 3})

        self.assertEqual(len(graph.nodes), 3)
        self.assertEqual(len(graph.edges), 2)
        neighbors = graph.neighbors(b.id)
        self.assertEqual(len(neighbors), 2)
        self.assertEqual(graph.get(b.id).features["pid"], 1)

        other = Graph()
        d = other.add_node("user", "0", "root", {"uid": 0})
        other.add_node("process", "1:2", "bash", {"pid": 1})
        other.add_edge(d.id, b.id, "runs_as")
        graph.merge(other)
        self.assertEqual(len(graph.nodes), 4)
        self.assertIn("runs_as", {edge.kind for edge in graph.edges.values()})

    def test_prune_keeps_priority_nodes(self) -> None:
        graph = Graph()
        graph.add_node("host", "h", "host")
        for index in range(4):
            graph.add_node("file", f"/f{index}", f"f{index}")
        graph.prune(2)
        self.assertEqual(len(graph.nodes), 2)
        self.assertTrue(any(node.kind == "host" for node in graph.nodes.values()))


if __name__ == "__main__":
    unittest.main()
