import contextlib
import csv
import io
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path

import simulated_annealing_brackets as search


class AnnealingTests(unittest.TestCase):
    def settings(self, **updates):
        settings = dict(iterations=500, restarts=2, initial_temp=2.0,
                        final_temp=0.01, seed=0, objective="exact")
        settings.update(updates)
        return settings

    def test_exact_search_returns_valid_reproducible_witness(self):
        adj = search.bracket_graph([1, 1, 1, 5])
        state = random.getstate()
        first = search.anneal(adj, **self.settings())
        second = search.anneal(adj, **self.settings())
        self.assertEqual(first, second)
        self.assertEqual(state, random.getstate())
        self.assertEqual(first["best_genus"], 2)
        rotation = first["genus_2_rotation"]
        for v in adj:
            self.assertEqual(sorted(rotation[v]), adj[v])
        # Independently traverse face boundaries to verify Euler characteristic.
        unused = {(v, u) for v in adj for u in adj[v]}
        faces = 0
        while unused:
            start = next(iter(unused))
            dart = start
            while dart in unused:
                unused.remove(dart)
                v, u = dart
                cycle = rotation[u]
                dart = (u, cycle[(cycle.index(v) + 1) % len(cycle)])
            self.assertEqual(dart, start)
            faces += 1
        self.assertEqual(len(adj) - sum(map(len, adj.values())) // 2 + faces, -2)

    def test_minimum_search_continues_below_two(self):
        result = search.run_bracket([1, 1, 1, 5], **self.settings(objective="minimum"))
        self.assertEqual(result["status"], "lower_genus_found")
        self.assertEqual(result["best_genus"], 1)  # K4,4 has genus 1.
        self.assertEqual(result["restarts_completed"], 2)
        self.assertGreater(result["uphill_moves_accepted"], 0)
        self.assertIsNotNone(result["genus_2_rotation"])

    def test_disconnected_and_impossible_brackets(self):
        disconnected = search.run_bracket([2, 2, 2, 2], **self.settings())
        self.assertEqual(disconnected["status"], "skipped_disconnected")
        impossible = search.run_bracket([1, 1, 1, 1], **self.settings())
        self.assertEqual(impossible["status"], "genus_2_impossible_by_upper_bound")

    def test_generator_preserves_noncyclic_orders_and_covers_small_range(self):
        expected = set()
        for bracket in itertools.product(range(1, 5), repeat=4):
            if sum(bracket) % 2:
                continue
            adj = search.bracket_graph(bracket)
            if search.is_connected(adj) and search.genus_upper_bound(adj) >= 2:
                expected.add(search.canonical_bracket(bracket))
        generated = list(search.generate_brackets(4, 16, 0))
        self.assertEqual(set(generated), expected)
        self.assertEqual(len(generated), len(expected))
        self.assertIn((1, 2, 3, 4), generated)
        self.assertIn((1, 2, 4, 3), generated)
        self.assertEqual(len(list(search.generate_brackets(limit=3))), 3)

    def test_invalid_brackets_and_search_parameters(self):
        for bracket in ([1, 2, 3], [0, 1, 1, 2], [1, 1, 1, 2], [1.5, 1, 1, 2.5]):
            with self.subTest(bracket=bracket), self.assertRaises(ValueError):
                search.bracket_graph(bracket)
        adj = search.bracket_graph([1, 1, 1, 5])
        for updates in (dict(iterations=0), dict(restarts=0), dict(final_temp=0),
                        dict(initial_temp=float("nan")), dict(final_temp=3),
                        dict(objective="unknown")):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                search.anneal(adj, **self.settings(**updates))
        with self.assertRaises(ValueError):
            search.anneal(search.bracket_graph([2, 2, 2, 2]))

    def test_csv_witness_and_existing_file_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch.csv"
            argv = ["--bracket", "1", "1", "1", "5", "--iterations", "500",
                    "--bracket", "2", "2", "2", "2", "--output", str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                search.main(argv)
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            rotation = {int(v): neighbors for v, neighbors in
                        json.loads(rows[0]["genus_2_rotation"]).items()}
            adj = search.bracket_graph([1, 1, 1, 5])
            self.assertEqual(search.genus_from_rotation(rotation, adj), 2)
            self.assertEqual(rows[1]["status"], "skipped_disconnected")
            original = output.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                search.main(argv)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
