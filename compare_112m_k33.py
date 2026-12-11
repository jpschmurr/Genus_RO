"""Compare exact K3,3 packings with saved annealing counterexamples."""

import argparse
import csv
import json
import math
import time
from itertools import combinations
from pathlib import Path

from k33_packing import maximum_edge_disjoint_k33, maximum_vertex_disjoint_k33
from simulated_annealing_brackets import bracket_graph, is_connected
from Billiards_Experiment.face_and_genus_counting_functions import genus_from_rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=Path('results_112m_20261202/results.csv'))
    parser.add_argument('--output', type=Path,
                        default=Path('results_112m_20261202/k33_comparison.csv'))
    parser.add_argument('--summary', type=Path,
                        default=Path('results_112m_20261202/k33_comparison_summary.json'))
    args = parser.parse_args()
    if len({p.resolve() for p in (args.input, args.output, args.summary)}) != 3:
        parser.error('Input and output paths must be distinct.')
    if args.output.exists() or args.summary.exists():
        parser.error('Choose new output paths; existing results are protected.')
    with args.input.open(newline='', encoding='utf-8') as stream:
        selected = [row for row in csv.DictReader(stream)
                    if row['lowest_genus'] and
                    int(row['lowest_genus']) != int(row['predicted_genus'])]
    if not selected:
        parser.error('No observed mismatches in the input.')
    started = time.perf_counter()
    results = []
    for row in selected:
        m = int(row['m'])
        adj = bracket_graph((1, 1, 2, m))
        assert is_connected(adj) and all(len(ns) == 4 for ns in adj.values())
        genus = int(row['lowest_genus'])
        rotation = {int(v): ns for v, ns in json.loads(row['best_rotation']).items()}
        assert set(rotation) == set(adj)
        assert all(sorted(rotation[v]) == adj[v] for v in adj)
        assert genus_from_rotation(rotation, adj) == genus

        vertex = maximum_vertex_disjoint_k33(adj)
        edge = maximum_edge_disjoint_k33(adj)
        assert vertex.count == edge.count  # Maximum degree four implies equality.

        # Independent enumeration: inspect every triple of vertices, rather
        # than the solver's index of neighbor triples. Every literal K3,3 is
        # counted twice, once for each choice of which side comes first.
        neighbors = {v: set(ns) for v, ns in adj.items()}
        directed_copies = max_common = 0
        for u, v, w in combinations(adj, 3):
            common = len(neighbors[u] & neighbors[v] & neighbors[w])
            max_common = max(max_common, common)
            directed_copies += math.comb(common, 3) if common >= 3 else 0
        assert directed_copies % 2 == 0
        literal_copies = directed_copies // 2
        assert literal_copies == vertex.candidate_count == edge.candidate_count
        for packing, edge_mode in [(vertex, False), (edge, True)]:
            occupied = set()
            for copy in packing.copies:
                assert len(copy.vertices) == 6 and len(copy.edges) == 9
                assert all(v in neighbors[u] for u in copy.left for v in copy.right)
                resources = copy.edges if edge_mode else copy.vertices
                assert not occupied & resources
                occupied.update(resources)

        results.append(dict(
            m=m, bracket=json.dumps([1, 1, 2, m]), vertices=len(adj),
            edges=sum(map(len, adj.values())) // 2,
            predicted_genus=int(row['predicted_genus']), best_observed_genus=genus,
            literal_k33_copies=literal_copies,
            maximum_vertex_disjoint_k33=vertex.count,
            maximum_edge_disjoint_k33=edge.count,
            matches_observed_genus=int(vertex.count == genus),
            max_common_neighbors_of_three_vertices=max_common,
            vertex_search_nodes=vertex.search_nodes, edge_search_nodes=edge.search_nodes,
            vertex_witnesses=json.dumps([dict(left=c.left, right=c.right) for c in vertex.copies]),
            edge_witnesses=json.dumps([dict(left=c.left, right=c.right) for c in edge.copies]),
        ))
        print(f'm={m}: best observed genus={genus}; literal copies={literal_copies}; '
              f'vertex packing={vertex.count}; edge packing={edge.count}; '
              f'max triple common neighbors={max_common}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = dict(
        input_file=str(args.input.resolve()), brackets_tested=len(results),
        m_values=[r['m'] for r in results],
        matching_observed_genus=sum(r['matches_observed_genus'] for r in results),
        zero_literal_copies=sum(r['literal_k33_copies'] == 0 for r in results),
        packings_are_exact=True, observed_genera_are_upper_bounds=True,
        independent_check='Enumerated every vertex triple and its common neighbors; '
                          'verified saved genus rotations and returned packing witnesses.',
        elapsed_seconds=round(time.perf_counter() - started, 6),
        interpretation='Literal K3,3 subgraphs only; subdivisions and minors are not counted.',
    )
    with args.summary.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
