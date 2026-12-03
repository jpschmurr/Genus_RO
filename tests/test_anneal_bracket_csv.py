import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from anneal_bracket_csv import (
    bracket_graph, count_encoded_faces, encode_graph, face_length_counts,
    genus_from_rotation, run_batch, search_bracket, update_vertex,
)


class CompiledAnnealingTests(unittest.TestCase):
    def test_encoded_faces_match_reference_after_swaps_and_undo(self):
        rng = np.random.default_rng(123)
        for bracket in ((1, 1, 1, 5), (1, 2, 3, 4), (1, 1, 31, 31)):
            adj = bracket_graph(bracket)
            vertices, darts, alpha, offsets = encode_graph(adj)
            order = np.arange(len(darts), dtype=np.int64)
            sigma = np.empty(len(darts), dtype=np.int64)
            visited = np.zeros(len(darts), dtype=np.int64)
            for v in range(len(vertices)):
                update_vertex(order, sigma, offsets[v], offsets[v + 1])
            for stamp in range(1, 101):
                v = int(rng.integers(len(vertices)))
                i, j = rng.choice(np.arange(offsets[v], offsets[v + 1]), 2, replace=False)
                order[i], order[j] = order[j], order[i]
                update_vertex(order, sigma, offsets[v], offsets[v + 1])
                rotation = {vertex: [darts[int(d)][1] for d in order[offsets[k]:offsets[k + 1]]]
                            for k, vertex in enumerate(vertices)}
                expected = sum(face_length_counts(rotation, adj).values())
                self.assertEqual(count_encoded_faces(sigma, alpha, visited, stamp), expected)
                if stamp % 2:
                    order[i], order[j] = order[j], order[i]
                    update_vertex(order, sigma, offsets[v], offsets[v + 1])

    def test_minimum_search_reproducible_and_validated(self):
        settings = dict(iterations=2000, restarts=2, seed=0)
        first = search_bracket((1, 1, 1, 5), **settings)
        second = search_bracket((1, 1, 1, 5), **settings)
        first.pop('elapsed_seconds')
        second.pop('elapsed_seconds')
        self.assertEqual(first, second)
        self.assertEqual(first['lowest_genus'], 1)
        self.assertEqual(first['proposals'], 4000)
        self.assertGreater(first['uphill_moves_accepted'], 0)
        rotation = {int(v): neighbors for v, neighbors in json.loads(first['best_rotation']).items()}
        self.assertEqual(genus_from_rotation(rotation, bracket_graph((1, 1, 1, 5))), 1)

    def test_batch_preserves_source_order_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output, summary_path = [Path(directory) / name
                                             for name in ('source.csv', 'output.csv', 'summary.csv')]
            source.write_text('a_1,a_2,a_3,a_4\n1,1,1,5\n1,1,1,7\n1,1,1,9\n')
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_batch(source, output, summary_path, 2,
                                    iterations=100, restarts=2, seed=7,
                                    initial_temp=2.0, final_temp=0.01)
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['a_4'] for row in rows], ['5', '7'])
            self.assertEqual([row['source_row'] for row in rows], ['1', '2'])
            self.assertEqual(summary['brackets_processed'], 2)
            self.assertEqual(summary['lowest_genus_ge_2_count'],
                             sum(int(row['lowest_genus']) >= 2 for row in rows))
            with self.assertRaises(FileExistsError):
                run_batch(source, output, summary_path, 2)


if __name__ == '__main__':
    unittest.main()
