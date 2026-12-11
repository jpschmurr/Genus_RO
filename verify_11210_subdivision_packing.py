"""Reproduce the exact edge-disjoint subdivision packing certificate for [1,1,2,10].

In a graph of maximum degree four, a branch vertex of one subdivision cannot
occur in another edge-disjoint subdivision: that would require at least five
incident edges. Two copies therefore need twelve distinct branch vertices.
On fourteen vertices, each copy could use at most two internal vertices.
Checking every induced eight-vertex subgraph for planarity rules out all such
copies, including smaller copies (which can be extended to eight host vertices).
"""

import argparse
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import time

import networkx as nx

from Billiards_Experiment.graph_generation_functions import make_billiard_graph_integers
from k33_subdivision_packing import (
    maximum_edge_disjoint_k33_subdivisions,
    validate_subdivision,
)


def verify():
    started = time.perf_counter()
    graph = nx.Graph(make_billiard_graph_integers([1, 1, 2, 10]))
    if len(graph) != 14 or any(d != 4 for _, d in graph.degree()):
        raise AssertionError('The certificate requires this fourteen-vertex 4-regular graph.')

    # Independent of the subdivision solver's branch selection and path routing.
    checked = 0
    for vertices in combinations(sorted(graph), 8):
        planar, _ = nx.check_planarity(graph.subgraph(vertices))
        if not planar:
            raise AssertionError(f'Nonplanar eight-vertex induced subgraph: {vertices}')
        checked += 1

    # Establish the matching lower bound with a validated explicit witness.
    search = maximum_edge_disjoint_k33_subdivisions(
        graph, time_limit=5, max_candidates=None,
    )
    if search.count != 1:
        raise AssertionError('Expected one subdivision witness.')
    for copy in search.copies:
        validate_subdivision(graph, copy)

    return {
        'bracket': [1, 1, 2, 10],
        'mode': 'edge-disjoint K3,3 subdivisions',
        'vertices': len(graph),
        'edges': sorted(sorted(edge) for edge in graph.edges()),
        'lower_bound': 1,
        'upper_bound': 1,
        'optimal': True,
        'independent_planarity_check': {
            'induced_subgraph_size': 8,
            'subgraphs_checked': checked,
            'all_planar': True,
            'minimum_subdivision_vertices': 9,
        },
        'upper_bound_proof': (
            'Maximum degree four prevents any branch vertex from occurring in '
            'another edge-disjoint subdivision. Two copies need twelve distinct '
            'branch vertices, leaving at most two internal vertices per copy. '
            'Every induced eight-vertex subgraph is planar, so every K3,3 '
            'subdivision needs at least nine vertices (three internal vertices). '
            'Thus two copies are impossible.'
        ),
        'copies': [asdict(copy) for copy in search.copies],
        'witness_search': asdict(search),
        'elapsed_seconds': round(time.perf_counter() - started, 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify()
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
