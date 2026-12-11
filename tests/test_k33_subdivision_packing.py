import contextlib
import io
import itertools
import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import networkx as nx

import k33_subdivision_packing as search


def subdivide(graph, u, v, middle):
    graph.remove_edge(u, v)
    graph.add_edges_from([(u, middle), (middle, v)])


def edge_subset_oracle(graph):
    """Independent exhaustive oracle, using edge subsets rather than routing."""
    edges = list(graph.edges())
    found = set()
    for size in range(9, len(edges) + 1):
        for subset in itertools.combinations(edges, size):
            subgraph = nx.Graph(subset)
            if subgraph.number_of_edges() != len(subgraph) + 3:
                continue
            branches = [v for v, degree in subgraph.degree() if degree == 3]
            if len(branches) != 6 or any(d not in (2, 3) for _, d in subgraph.degree()):
                continue
            if not nx.is_connected(subgraph):
                continue
            # Suppress one degree-two vertex at a time in a multigraph; loops
            # and parallel edges must survive until the final isomorphism test.
            reduced = nx.MultiGraph(subgraph)
            for v in list(subgraph):
                if v in branches:
                    continue
                neighbors = list(reduced.neighbors(v))
                if len(neighbors) != 2:
                    break
                a, b = neighbors
                reduced.remove_node(v)
                reduced.add_edge(a, b)
            else:
                if (len(reduced) == 6 and reduced.number_of_edges() == 9 and
                        all(reduced.number_of_edges(u, v) == 1 for u, v in reduced.edges()) and
                        nx.is_isomorphic(nx.Graph(reduced), nx.complete_bipartite_graph(3, 3))):
                    found.add(frozenset(frozenset(edge) for edge in subset))
    return found


def shared_internal_graph(extra_vertex=False):
    first = nx.complete_bipartite_graph(3, 3)
    subdivide(first, 0, 3, 6)
    second = nx.relabel_nodes(first, {v: (6 if v == 6 else v + 7) for v in first})
    graph = nx.compose(first, second)
    if extra_vertex:
        subdivide(graph, 0, 6, 20)
    return graph


class SubdivisionPackingTests(unittest.TestCase):
    def check(self, graph, vertex_count, edge_count, **settings):
        before = {v: set(graph[v]) for v in graph}
        for edge_mode, solve, expected in [
            (False, search.maximum_vertex_disjoint_k33_subdivisions, vertex_count),
            (True, search.maximum_edge_disjoint_k33_subdivisions, edge_count),
        ]:
            result = solve(graph, time_limit=None, max_candidates=None, **settings)
            self.assertTrue(result.optimal, result)
            self.assertEqual(result.count, expected)
            self.assertEqual(result.upper_bound, expected)
            used = set()
            for copy in result.copies:
                self.assertTrue(search.validate_subdivision(graph, copy))
                resources = copy.edges if edge_mode else copy.vertices
                self.assertFalse(used & resources)
                used.update(resources)
        self.assertEqual(before, {v: set(graph[v]) for v in graph})

    def test_known_optima(self):
        self.check(nx.Graph(), 0, 0)
        self.check(nx.grid_2d_graph(4, 4), 0, 0)
        self.check(nx.complete_graph(5), 0, 0)
        self.check(nx.complete_bipartite_graph(3, 3), 1, 1)
        self.check(nx.complete_bipartite_graph(3, 6), 1, 2)
        self.check(nx.disjoint_union_all([nx.complete_bipartite_graph(3, 3)] * 3), 3, 3)

    def test_degree_two_chains_and_host_bipartition(self):
        graph = nx.complete_bipartite_graph(3, 3)
        for i, (u, v) in enumerate(list(graph.edges()), 6):
            subdivide(graph, u, v, i)
        colors = nx.bipartite.color(graph)
        self.assertEqual(len({colors[v] for v in range(6)}), 1)
        graph.add_edges_from([(0, 100), (100, 101)])  # Pendant tree is irrelevant.
        self.check(graph, 1, 1, seed_rounds=0)

    def test_edge_disjoint_can_share_internal_degree_four_vertex(self):
        graph = shared_internal_graph()
        self.assertEqual(max(dict(graph.degree()).values()), 4)
        self.check(graph, 1, 2)

    def test_articulation_conflicts_and_variable_candidate_sizes(self):
        graph = shared_internal_graph(extra_vertex=True)
        self.check(graph, 1, 2, seed_rounds=0)
        result = search.maximum_vertex_disjoint_k33_subdivisions(
            graph, time_limit=None, max_candidates=None, seed_rounds=0)
        self.assertTrue(result.enumeration_complete)
        self.assertTrue(result.candidate_pool_optimal)
        self.assertGreater(result.packing_nodes, 0)

    def test_parallel_compressed_chains_are_preserved(self):
        graph = nx.complete_bipartite_graph(3, 3)
        graph.add_edges_from([(0, 6), (6, 3)])
        expected = edge_subset_oracle(graph)
        actual = {c.edges for c in search._enumerate_block(
            graph, None, True, search._Budget(None, None))}
        self.assertEqual(len(expected), 2)
        self.assertEqual(actual, expected)

    def test_bipartite_no_literal_copy_improves_size_bound(self):
        graph = nx.complete_bipartite_graph(3, 3)
        subdivide(graph, 0, 3, 6)
        subdivide(graph, 0, 6, 7)
        # Eight-vertex K3,3 subdivision plus irrelevant nodes: no seven-vertex
        # subdivision can occur in a bipartite graph without a literal copy.
        self.assertTrue(nx.is_bipartite(graph))
        self.check(graph, 1, 1, seed_rounds=0)

    def test_candidate_enumeration_against_independent_edge_subset_oracle(self):
        rng = random.Random(20261208)
        graphs = []
        for trial in range(8):
            graph = nx.complete_bipartite_graph(3, 3)
            subdivide(graph, 0, 3, 6)
            if trial % 2:
                subdivide(graph, 1, 4, 7)
            missing = list(nx.non_edges(graph))
            rng.shuffle(missing)
            graph.add_edges_from(missing[:trial % 3])
            graphs.append(graph)
        graphs.append(nx.complete_graph(5))
        for graph in graphs:
            expected = edge_subset_oracle(graph)
            for flows in (False, True):
                copies = tuple(search._enumerate_block(
                    graph, None, flows, search._Budget(None, None)))
                self.assertEqual({c.edges for c in copies}, expected)
                for copy in copies:
                    self.assertTrue(search.validate_subdivision(graph, copy))

    def test_k5_certificate_is_not_a_negative_k33_answer(self):
        original = nx.check_planarity

        def k5_certificate(graph, counterexample=False):
            if counterexample:
                return False, nx.complete_graph(5)
            return original(graph)

        with patch.object(search.nx, 'check_planarity', side_effect=k5_certificate):
            result = search.maximum_vertex_disjoint_k33_subdivisions(
                nx.complete_graph(6), time_limit=None, max_candidates=None, seed_rounds=1)
        self.assertEqual(result.count, 1)
        self.assertTrue(result.optimal)
        self.assertGreater(result.enumeration_nodes, 0)

    def test_limits_never_claim_unproved_absence_or_optimality(self):
        graph = nx.complete_bipartite_graph(3, 6)
        solve = search.maximum_edge_disjoint_k33_subdivisions
        timed = solve(graph, time_limit=0)
        self.assertEqual((timed.count, timed.upper_bound, timed.optimal), (0, 2, False))
        self.assertEqual(timed.stop_reason, 'time_limit')
        limited = solve(graph, time_limit=None, max_candidates=1, seed_rounds=0)
        self.assertEqual((limited.count, limited.upper_bound, limited.optimal), (1, 2, False))
        self.assertFalse(limited.enumeration_complete)
        self.assertTrue(limited.candidate_pool_optimal)
        self.assertEqual(limited.stop_reason, 'max_candidates')
        nodes = solve(graph, time_limit=None, max_enumeration_nodes=1, seed_rounds=0)
        self.assertFalse(nodes.optimal)
        self.assertEqual(nodes.stop_reason, 'max_enumeration_nodes')
        graph = nx.complete_bipartite_graph(3, 3)
        subdivide(graph, 0, 3, 6)
        capped = solve(graph, time_limit=None, max_subdivision_vertices=6, seed_rounds=0)
        self.assertEqual((capped.count, capped.upper_bound, capped.optimal), (0, 1, False))
        self.assertEqual(capped.stop_reason, 'max_subdivision_vertices')

    def test_labels_validation_and_invalid_witnesses(self):
        labels = ['x', ('a', 1), None, 2.5, frozenset({7}), 99]
        adj = {v: list(labels[3:] if i < 3 else labels[:3]) for i, v in enumerate(labels)}
        result = search.maximum_vertex_disjoint_k33_subdivisions(adj)
        self.assertEqual(result.count, 1)
        copy = result.copies[0]
        self.assertEqual(copy.vertices, frozenset(labels))
        self.assertTrue(search.validate_subdivision(adj, copy))
        with self.assertRaises(ValueError):
            search.validate_subdivision(adj, replace(copy, paths=copy.paths[:-1]))
        with self.assertRaises(ValueError):
            search.validate_subdivision(adj, replace(copy, paths=(copy.paths[1],) + copy.paths[1:]))
        for settings in [dict(time_limit=-1), dict(time_limit=float('nan')),
                         dict(max_candidates=0), dict(max_subdivision_vertices=5),
                         dict(max_enumeration_nodes=0), dict(seed_rounds=-1)]:
            with self.assertRaises(ValueError):
                search.maximum_vertex_disjoint_k33_subdivisions(adj, **settings)
        for graph in [nx.DiGraph(), nx.MultiGraph(), {0: [0]}, {0: [1], 1: []}]:
            with self.assertRaises(ValueError):
                search.maximum_vertex_disjoint_k33_subdivisions(graph)

    def test_cli_reports_bounds_and_original_paths(self):
        graph = shared_internal_graph()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.json'
            path.write_text(json.dumps({'edges': list(graph.edges())}))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                search.main(['--edges-json', str(path), '--time-limit', '0', '--max-candidates', '0'])
            results = json.loads(output.getvalue())
            self.assertEqual(results['vertex']['count'], 1)
            self.assertEqual(results['edge']['count'], 2)
            for mode in results.values():
                self.assertTrue(mode['optimal'])
                self.assertTrue(all(len(copy['paths']) == 9 for copy in mode['copies']))


if __name__ == '__main__':
    unittest.main()
