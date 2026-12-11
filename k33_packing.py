"""Exact maximum vertex-disjoint and edge-disjoint K3,3 subgraph packings.

Accepts undirected adjacency mappings or simple NetworkX graphs. Copies need
not be induced: extra edges are allowed, but subdivisions/minors do not count.
Enumeration and branch-and-bound are exhaustive; dense inputs can be expensive.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


@dataclass(frozen=True)
class K33Copy:
    left: tuple[Hashable, Hashable, Hashable]
    right: tuple[Hashable, Hashable, Hashable]

    @property
    def vertices(self):
        return frozenset(self.left + self.right)

    @property
    def edges(self):
        return frozenset(frozenset((u, v)) for u in self.left for v in self.right)


@dataclass(frozen=True)
class PackingResult:
    copies: tuple[K33Copy, ...]
    candidate_count: int
    search_candidates: int
    search_nodes: int

    @property
    def count(self):
        return len(self.copies)


def _normalize_graph(graph):
    if hasattr(graph, 'is_directed') and graph.is_directed():
        raise ValueError('A simple undirected graph is required, not a directed graph.')
    if hasattr(graph, 'is_multigraph') and graph.is_multigraph():
        raise ValueError('Multigraphs are not supported.')
    adjacency = graph.adj if hasattr(graph, 'adj') else graph
    if not isinstance(adjacency, Mapping):
        raise TypeError('Pass an adjacency mapping or a simple NetworkX graph.')
    labels = tuple(adjacency)
    index = {v: i for i, v in enumerate(labels)}
    neighbors = []
    for v in labels:
        adjacent = list(adjacency[v])
        if len(set(adjacent)) != len(adjacent):
            raise ValueError(f'Duplicate neighbors at vertex {v!r}.')
        if v in adjacent:
            raise ValueError('Self-loops are not supported.')
        if any(u not in index for u in adjacent):
            raise ValueError('Every neighbor must also be an adjacency key.')
        neighbors.append({index[u] for u in adjacent})
    if any(v not in neighbors[u] for v, adjacent in enumerate(neighbors) for u in adjacent):
        raise ValueError('The adjacency mapping must be symmetric.')
    return labels, neighbors


def enumerate_k33(graph):
    """Return each (unordered pair of three-vertex sides) exactly once.

    Index triples of neighbors by their common centers. A triple with at
    least three common centers yields one copy per triple of those centers.
    Integer indices avoid requiring vertex labels to be mutually orderable.
    """
    labels, neighbors = _normalize_graph(graph)
    centers = defaultdict(list)
    for v, adjacent in enumerate(neighbors):
        # Every vertex of a copy must have at least three incident edges.
        eligible = sorted(u for u in adjacent if len(neighbors[u]) >= 3)
        for triple in combinations(eligible, 3):
            centers[triple].append(v)
    copies = []
    for left, common in sorted(centers.items()):
        for right in combinations(common, 3):
            if left < right:  # Quotient only by exchanging the two sides.
                copies.append(K33Copy(tuple(labels[v] for v in left),
                                      tuple(labels[v] for v in right)))
    return tuple(copies)


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _clique_cover_bound(active, conflicts, cutoff):
    """Partition candidates into conflict cliques; at most one per clique.

    Stop when the bound can no longer prune against cutoff. The sentinel
    cutoff+1 then means 'no pruning', rather than an exact cover size.
    """
    count = 0
    while active:
        count += 1
        if count > cutoff:
            return count
        pool = active
        while pool:
            bit = pool & -pool
            v = bit.bit_length() - 1
            active ^= bit
            pool = pool & active & conflicts[v]
    return count


def _solve_component(component, conflicts, masks, resources_per_copy):
    # A greedy maximal packing supplies a lower bound, never an optimality claim.
    active, best = component, ()
    while active:
        v = min(_bits(active), key=lambda i: (conflicts[i] & active).bit_count())
        best += (v,)
        active &= ~conflicts[v]
    stack = [(component, ())]
    nodes = 0
    while stack:
        active, chosen = stack.pop()
        nodes += 1
        if len(chosen) > len(best):
            best = chosen
        needed = len(best) - len(chosen)
        if active.bit_count() <= needed:
            continue
        resources = 0
        for v in _bits(active):
            resources |= masks[v]
        if resources.bit_count() // resources_per_copy <= needed:
            continue
        if _clique_cover_bound(active, conflicts, needed) <= needed:
            continue
        v = max(_bits(active), key=lambda i: (conflicts[i] & active).bit_count())
        # Every solution either excludes v or includes v and excludes its
        # conflicts. Explicit stack avoids Python's recursion-depth limit.
        stack.append((active & ~(1 << v), chosen))
        stack.append((active & ~conflicts[v], chosen + (v,)))
    return best, nodes


def _maximum_packing(graph, *, shared_vertices):
    copies = enumerate_k33(graph)
    resource_index, representatives = {}, {}
    for i, copy in enumerate(copies):
        resources = copy.edges if shared_vertices else copy.vertices
        mask = 0
        for resource in resources:
            if resource not in resource_index:
                resource_index[resource] = len(resource_index)
            mask |= 1 << resource_index[resource]
        # Equal resource sets are interchangeable for packing. In vertex mode
        # different bipartitions on the same six vertices need only one witness.
        representatives.setdefault(mask, i)
    masks = list(representatives)
    original_indices = list(representatives.values())
    users = [0] * len(resource_index)
    for i, mask in enumerate(masks):
        for resource in _bits(mask):
            users[resource] |= 1 << i
    conflicts = []
    for mask in masks:
        conflict = 0
        for resource in _bits(mask):
            conflict |= users[resource]
        conflicts.append(conflict)

    # Independent conflict components can be optimized separately and added.
    remaining = (1 << len(masks)) - 1
    selected, nodes = [], 0
    while remaining:
        frontier = remaining & -remaining
        component = 0
        while frontier:
            component |= frontier
            remaining &= ~frontier
            adjacent = 0
            for v in _bits(frontier):
                adjacent |= conflicts[v]
            frontier = adjacent & remaining
        best, explored = _solve_component(component, conflicts, masks,
                                          9 if shared_vertices else 6)
        selected.extend(best)
        nodes += explored
    result = tuple(copies[original_indices[i]] for i in sorted(selected))
    return PackingResult(result, len(copies), len(masks), nodes)


def maximum_vertex_disjoint_k33(graph):
    """Find a maximum packing in which no vertex belongs to two copies."""
    return _maximum_packing(graph, shared_vertices=False)


def maximum_edge_disjoint_k33(graph):
    """Find a maximum packing in which copies may share vertices, but no edges.

    Only the nine selected cross-edges of each copy are occupied; extra host
    edges among the same vertices are not part of that copy.
    """
    return _maximum_packing(graph, shared_vertices=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bracket', nargs=4, type=int)
    source.add_argument('--edges-json', type=Path,
                        help='JSON object with edges [[u,v],...], and optional nodes list.')
    parser.add_argument('--mode', choices=('vertex', 'edge', 'both'), default='both')
    args = parser.parse_args(argv)
    try:
        if args.bracket is not None:
            from Billiards_Experiment.graph_generation_functions import make_billiard_graph_integers
            graph = make_billiard_graph_integers(args.bracket)
        else:
            data = json.loads(args.edges_json.read_text(encoding='utf-8'))
            graph = {v: set() for v in data.get('nodes', [])}
            for u, v in data['edges']:
                graph.setdefault(u, set()).add(v)
                graph.setdefault(v, set()).add(u)
        output = {}
        for mode, solve in [('vertex', maximum_vertex_disjoint_k33),
                            ('edge', maximum_edge_disjoint_k33)]:
            if args.mode not in (mode, 'both'):
                continue
            result = solve(graph)
            output[mode] = dict(count=result.count, optimal=True,
                                candidate_count=result.candidate_count,
                                search_candidates=result.search_candidates,
                                search_nodes=result.search_nodes,
                                copies=[dict(left=c.left, right=c.right) for c in result.copies])
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
