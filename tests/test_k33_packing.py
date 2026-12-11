import contextlib
import io
import itertools
import json
import random
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

import networkx as nx

from k33_packing import (
    _solve_component, enumerate_k33, main, maximum_edge_disjoint_k33,
    maximum_vertex_disjoint_k33,
)


def exhaustive_copies(graph):
    """Independent oracle: inspect every six-set and its ten bipartitions."""
    copies = set()
    for vertices in itertools.combinations(graph, 6):
        for tail in itertools.combinations(vertices[1:], 2):
            left = frozenset((vertices[0],) + tail)
            right = frozenset(vertices) - left
            if all(graph.has_edge(u, v) for u in left for v in right):
                copies.add(frozenset((left, right)))
    return copies


def exhaustive_packing(copies, edge_mode):
    resources = []
    for sides in copies:
        left, right = tuple(sides)
        resources.append(frozenset(frozenset((u, v)) for u in left for v in right)
                         if edge_mode else left | right)

    @lru_cache(None)
    def visit(i, occupied):
        if i == len(resources):
            return 0
        best = visit(i + 1, occupied)
        if not occupied & resources[i]:
            best = max(best, 1 + visit(i + 1, occupied | resources[i]))
        return best

    return visit(0, frozenset())


class K33PackingTests(unittest.TestCase):
    def assert_valid(self, graph, result, edge_mode):
        used = set()
        for copy in result.copies:
            self.assertEqual(len(copy.vertices), 6)
            self.assertEqual(len(copy.edges), 9)
            self.assertTrue(all(graph.has_edge(u, v) for u in copy.left for v in copy.right))
            resources = copy.edges if edge_mode else copy.vertices
            self.assertFalse(used & resources)
            used.update(resources)

    def check(self, graph, vertex_count, edge_count):
        before = dict((v, set(graph[v])) for v in graph)
        for edge_mode, solve, expected in [
            (False, maximum_vertex_disjoint_k33, vertex_count),
            (True, maximum_edge_disjoint_k33, edge_count),
        ]:
            result = solve(graph)
            self.assertEqual(result.count, expected)
            self.assert_valid(graph, result, edge_mode)
        self.assertEqual(before, dict((v, set(graph[v])) for v in graph))

    def test_known_optima_and_shared_vertices(self):
        self.check(nx.Graph(), 0, 0)
        self.check(nx.path_graph(12), 0, 0)
        self.check(nx.complete_bipartite_graph(3, 3), 1, 1)
        self.check(nx.complete_bipartite_graph(3, 6), 1, 2)
        self.check(nx.complete_bipartite_graph(6, 6), 2, 4)
        self.check(nx.complete_bipartite_graph(4, 8), 1, 2)
        self.check(nx.disjoint_union_all([nx.complete_bipartite_graph(3, 3)] * 30), 30, 30)

    def test_copies_sharing_just_one_vertex(self):
        graph = nx.Graph()
        graph.add_edges_from(itertools.product([0, 1, 2], [3, 4, 5]))
        graph.add_edges_from(itertools.product([0, 6, 7], [8, 9, 10]))
        self.check(graph, 1, 2)

    def test_non_induced_copies_and_bipartition_deduplication(self):
        graph = nx.complete_graph(6)
        self.assertEqual(len(enumerate_k33(graph)), 10)
        vertex_result = maximum_vertex_disjoint_k33(graph)
        self.assertEqual(vertex_result.candidate_count, 10)
        self.assertEqual(vertex_result.search_candidates, 1)
        self.check(graph, 1, 1)
        self.assertEqual(len(enumerate_k33(nx.complete_bipartite_graph(6, 6))), 400)

    def test_subdivision_is_not_a_literal_copy(self):
        graph = nx.complete_bipartite_graph(3, 3)
        graph.remove_edge(0, 3)
        graph.add_edges_from([(0, 6), (6, 3)])
        self.check(graph, 0, 0)

    def test_mixed_labels_and_mapping_input(self):
        labels = ['a', 7, ('tuple', 1), None, 2.5, frozenset({4})]
        graph = dict((v, list(labels[3:] if i < 3 else labels[:3]))
                     for i, v in enumerate(labels))
        for solve in (maximum_vertex_disjoint_k33, maximum_edge_disjoint_k33):
            result = solve(graph)
            self.assertEqual(result.count, 1)
            self.assertEqual(result.copies[0].vertices, frozenset(labels))

    def test_random_graphs_against_exhaustive_oracles(self):
        rng = random.Random(20261208)
        graphs = [nx.gnp_random_graph(8, 0.55, seed=i) for i in range(15)]
        for _ in range(10):
            graph = nx.disjoint_union(nx.complete_bipartite_graph(3, 3),
                                      nx.complete_bipartite_graph(3, 3))
            for u, v in itertools.combinations(graph, 2):
                if not graph.has_edge(u, v) and rng.random() < 0.08:
                    graph.add_edge(u, v)
            graphs.append(graph)
        for graph in graphs:
            expected = exhaustive_copies(graph)
            actual = {frozenset((frozenset(c.left), frozenset(c.right)))
                      for c in enumerate_k33(graph)}
            self.assertEqual(actual, expected)
            for edge_mode, solve in [(False, maximum_vertex_disjoint_k33),
                                      (True, maximum_edge_disjoint_k33)]:
                result = solve(graph)
                self.assertEqual(result.count, exhaustive_packing(expected, edge_mode))
                self.assert_valid(graph, result, edge_mode)

    def test_invalid_graphs(self):
        invalid = [{0: [0]}, {0: [1]}, {0: [1], 1: []},
                   {0: [1, 1], 1: [0]}, nx.DiGraph(), nx.MultiGraph()]
        for graph in invalid:
            for solve in (maximum_vertex_disjoint_k33, maximum_edge_disjoint_k33):
                with self.subTest(graph=graph), self.assertRaises(ValueError):
                    solve(graph)
        with self.assertRaises(TypeError):
            enumerate_k33([(0, 1)])

    def test_branching_and_bounds_against_exhaustive_resource_packings(self):
        # Exercise actual backtracking, including branches that cannot improve
        # the incumbent; the structured graph examples often prune at the root.
        rng = random.Random(17)
        branching_seen = False
        for width in (6, 9):
            for _ in range(12):
                masks = [sum(1 << v for v in rng.sample(range(4 * width), width))
                         for _ in range(16)]
                conflicts = [sum(1 << j for j, other in enumerate(masks) if mask & other)
                             for mask in masks]
                best, nodes = _solve_component((1 << len(masks)) - 1,
                                                conflicts, masks, width)
                branching_seen |= nodes > 1
                expected = 0
                # At most four copies fit; inspect every candidate subset of
                # each possible size, with no branch-and-bound machinery.
                for size in range(1, 5):
                    if any(all(not (a & b) for a, b in itertools.combinations(group, 2))
                           for group in itertools.combinations(masks, size)):
                        expected = size
                self.assertEqual(len(best), expected)
                self.assertTrue(all(not (masks[a] & masks[b])
                                    for a, b in itertools.combinations(best, 2)))
        self.assertTrue(branching_seen)

    def test_json_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'graph.json'
            source.write_text(json.dumps({'edges': list(nx.complete_bipartite_graph(3, 6).edges)}))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(['--edges-json', str(source)])
            result = json.loads(output.getvalue())
            self.assertEqual(result['vertex']['count'], 1)
            self.assertEqual(result['edge']['count'], 2)
            self.assertTrue(result['edge']['optimal'])


if __name__ == '__main__':
    unittest.main()
