"""Certified bounds for vertex/edge-disjoint K3,3 subdivision packings.

The default 30-second cooperative time budget and 1000-candidate limit may
return a lower bound. Disable both for exhaustive search. Every returned copy
includes its nine original-graph paths. Extra host edges are permitted.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import time
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import networkx as nx

from k33_packing import _bits, _clique_cover_bound, _normalize_graph


@dataclass(frozen=True)
class K33Subdivision:
    left: tuple
    right: tuple
    # Row-major order: left[0] to each right vertex, then left[1], etc.
    paths: tuple[tuple, ...]

    @property
    def vertices(self):
        return frozenset(v for path in self.paths for v in path)

    @property
    def edges(self):
        return frozenset(frozenset((u, v)) for path in self.paths
                         for u, v in zip(path, path[1:]))


@dataclass(frozen=True)
class SubdivisionPackingResult:
    copies: tuple[K33Subdivision, ...]
    upper_bound: int
    enumeration_complete: bool
    candidate_pool_optimal: bool
    candidates_found: int
    search_candidates: int
    enumeration_nodes: int
    packing_nodes: int
    stop_reason: str
    elapsed_seconds: float

    @property
    def count(self):
        return len(self.copies)

    @property
    def lower_bound(self):
        return self.count

    @property
    def optimal(self):
        return self.count == self.upper_bound


def validate_subdivision(graph, copy):
    """Raise ValueError for an invalid witness; otherwise return True."""
    labels, neighbors = _normalize_graph(graph)
    adjacency = {v: {labels[u] for u in neighbors[i]} for i, v in enumerate(labels)}
    branches = set(copy.left + copy.right)
    if len(copy.left) != 3 or len(copy.right) != 3 or len(branches) != 6:
        raise ValueError('A subdivision needs six distinct branch vertices.')
    if len(copy.paths) != 9:
        raise ValueError('A subdivision needs nine paths in left/right product order.')
    internal, edges = set(), set()
    for (source, target), path in zip(product(copy.left, copy.right), copy.paths):
        if len(path) < 2 or path[0] != source or path[-1] != target:
            raise ValueError('Incorrect path endpoints.')
        if len(set(path)) != len(path) or any(v not in adjacency for v in path):
            raise ValueError('Paths must be simple and use host vertices.')
        middle = set(path[1:-1])
        if middle & (branches | internal):
            raise ValueError('Path interiors must be mutually disjoint and avoid branches.')
        internal.update(middle)
        for u, v in zip(path, path[1:]):
            edge = frozenset((u, v))
            if v not in adjacency[u] or edge in edges:
                raise ValueError('Missing or reused path edge.')
            edges.add(edge)
    return True


class _LimitReached(Exception):
    pass


class _OptimalFound(Exception):
    pass


class _Budget:
    def __init__(self, time_limit, max_enumeration_nodes):
        self.started = time.perf_counter()
        self.deadline = math.inf if time_limit is None else self.started + time_limit
        # Reserve the final fifth for packing the candidates already found.
        self.enumeration_deadline = (math.inf if time_limit is None else
                                     self.started + 0.8 * time_limit)
        self.packing_phase = False
        self.max_enumeration_nodes = max_enumeration_nodes
        self.enumeration_nodes = self.packing_nodes = 0

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise _LimitReached('time_limit')
        if not self.packing_phase and time.perf_counter() >= self.enumeration_deadline:
            raise _LimitReached('enumeration_time_limit')

    def visit(self):
        self.check()
        if (self.max_enumeration_nodes is not None and
                self.enumeration_nodes >= self.max_enumeration_nodes):
            raise _LimitReached('max_enumeration_nodes')
        self.enumeration_nodes += 1


def _resource_bound(graph, edge_mode, minimum_vertices=6):
    degrees = [d for _, d in graph.degree()]
    if edge_mode:
        # Each copy has six degree-three branches. A host vertex can serve
        # as a branch at most floor(degree/3) times in an edge-disjoint packing.
        return min(graph.number_of_edges() // (minimum_vertices + 3),
                   sum(d // 3 for d in degrees) // 6)
    return min(graph.number_of_nodes() // minimum_vertices,
               sum(d >= 3 for d in degrees) // 6)


def _has_literal_copy(graph, budget):
    counts = {}
    for v in graph:
        for triple in combinations(sorted(u for u in graph[v] if graph.degree(u) >= 3), 3):
            budget.check()
            counts[triple] = counts.get(triple, 0) + 1
            if counts[triple] == 3:
                return True
    return False


def _compress(block):
    """Keep parallel chains separately, with their original vertex masks."""
    kernel = {v: [] for v in block if block.degree(v) != 2}
    visited = set()
    for start in sorted(kernel):
        for neighbor in sorted(block[start]):
            if frozenset((start, neighbor)) in visited:
                continue
            path = [start, neighbor]
            visited.add(frozenset((start, neighbor)))
            while path[-1] not in kernel:
                previous, current = path[-2:]
                nxt = next(v for v in block[current] if v != previous)
                visited.add(frozenset((current, nxt)))
                path.append(nxt)
            end = path[-1]
            if end == start:
                continue  # A simple subdivision path cannot traverse a loop.
            mask = sum(1 << v for v in path)
            kernel[start].append((end, tuple(path), mask, len(path) - 1))
            kernel[end].append((start, tuple(reversed(path)), mask, len(path) - 1))
    for arcs in kernel.values():
        arcs.sort(key=lambda arc: (arc[3], arc[0], arc[1]))
    return kernel


def _distances(kernel, target, blocked, budget):
    distances, heap = {target: 0}, [(0, target)]
    while heap:
        budget.check()
        distance, v = heapq.heappop(heap)
        if distance != distances[v]:
            continue
        for u, _, mask, length in kernel[v]:
            if mask & blocked:
                continue
            candidate = distance + length
            if candidate < distances.get(u, math.inf):
                distances[u] = candidate
                heapq.heappush(heap, (candidate, u))
    return distances


def _paths(kernel, source, target, blocked, max_edges, distances, budget):
    # Iterative DFS avoids a recursion limit on long original paths.
    stack = [(source, (source,), 1 << source)]
    while stack:
        budget.visit()
        current, path, used = stack.pop()
        if current == target:
            yield path, used & ~((1 << source) | (1 << target))
            continue
        options = sorted(kernel[current],
                         key=lambda arc: (arc[3] + distances.get(arc[0], math.inf), arc[1]))
        for nxt, chain, mask, length in reversed(options):
            if mask & blocked or (mask & ~(1 << current)) & used:
                continue
            if len(path) - 1 + length + distances.get(nxt, math.inf) > max_edges:
                continue
            stack.append((nxt, path + chain[1:], used | mask))


def _flow_possible(kernel, source, targets, branch_mask, used, budget):
    """Necessary fan condition, not a sufficient nine-path routing test."""
    budget.check()
    allowed_branches = sum(1 << v for v in [source, *targets])
    blocked = used | (branch_mask & ~allowed_branches)
    flow = nx.DiGraph()
    sink = 2 * (max(kernel) + 1)
    for v in kernel:
        if (1 << v) & blocked:
            continue
        flow.add_edge(2 * v, 2 * v + 1, capacity=len(targets) if v == source else 1)
        if v in targets:
            flow.add_edge(2 * v + 1, sink, capacity=1)
            continue  # A branch endpoint cannot be an internal path vertex.
        for u, _, mask, _ in kernel[v]:
            if u != source and not mask & blocked:
                flow.add_edge(2 * v + 1, 2 * u, capacity=1)
    residual = nx.algorithms.flow.edmonds_karp(flow, 2 * source, sink,
                                             capacity='capacity', cutoff=len(targets))
    budget.check()
    return residual.graph['flow_value'] >= len(targets)


def _enumerate_block(block, max_vertices, flow_pruning, budget):
    kernel = _compress(block)
    # Parallel arcs through one neighbor cannot provide different internally
    # disjoint branches to three distinct opposite endpoints.
    eligible = sorted(v for v in kernel if len({arc[0] for arc in kernel[v]}) >= 3)
    cap = min(len(block), max_vertices if max_vertices is not None else len(block))
    for branches in combinations(eligible, 6):
        budget.visit()
        branch_mask = sum(1 << v for v in branches)
        for tail in combinations(branches[1:], 2):
            left = (branches[0],) + tail
            right = tuple(v for v in branches if v not in left)
            pairs = tuple(product(left, right))

            def route(pending, used, paths):
                budget.visit()
                if not pending:
                    yield K33Subdivision(left, right, tuple(paths[pair] for pair in pairs))
                    return
                choices, minimum_internal = [], 0
                for source, target in pending:
                    blocked = used | (branch_mask & ~((1 << source) | (1 << target)))
                    distances = _distances(kernel, target, blocked, budget)
                    if source not in distances:
                        return
                    minimum_internal += distances[source] - 1
                    viable = sum(not mask & blocked and nxt in distances
                                 for nxt, _, mask, _ in kernel[source])
                    choices.append((viable, -distances[source], source, target, blocked, distances))
                if 6 + used.bit_count() + minimum_internal > cap:
                    return
                if flow_pruning and len(pending) == 9:
                    for source in branches:
                        targets = [v if u == source else u for u, v in pending
                                   if source in (u, v)]
                        if not _flow_possible(kernel, source, targets, branch_mask, used, budget):
                            return
                _, _, source, target, blocked, distances = min(choices, key=lambda c: c[:4])
                pair = (source, target)
                other = tuple(p for p in pending if p != pair)
                remaining_minimum = minimum_internal - (distances[source] - 1)
                max_edges = cap - 6 - used.bit_count() - remaining_minimum + 1
                for path, interior in _paths(kernel, source, target, blocked,
                                             max_edges, distances, budget):
                    paths[pair] = path
                    yield from route(other, used | interior, paths)
                    del paths[pair]

            yield from route(pairs, 0, {})


def _certificate_copy(certificate):
    if not certificate or not nx.is_connected(certificate):
        return None
    if any(d not in (2, 3) for _, d in certificate.degree()):
        return None  # Includes K5 certificates; never interpret as absence of K3,3.
    branches = [v for v, d in certificate.degree() if d == 3]
    if len(branches) != 6:
        return None
    kernel = _compress(certificate)
    skeleton = nx.Graph()
    paths = {}
    for u in kernel:
        for v, path, _, _ in kernel[u]:
            if (u, v) in paths:
                return None
            paths[u, v] = path
            skeleton.add_edge(u, v)
    if skeleton.number_of_edges() != 9 or not nx.is_bipartite(skeleton):
        return None
    colors = nx.bipartite.color(skeleton)
    first = colors[min(branches)]
    left = tuple(sorted(v for v in branches if colors[v] == first))
    right = tuple(sorted(v for v in branches if colors[v] != first))
    if len(left) != 3 or len(right) != 3:
        return None
    return K33Subdivision(left, right, tuple(paths[u, v] for u, v in product(left, right)))


class _Pool:
    def __init__(self, graph, edge_mode, upper_bound, max_candidates, max_vertices, budget):
        self.graph, self.edge_mode, self.upper_bound = graph, edge_mode, upper_bound
        self.max_candidates, self.max_vertices, self.budget = max_candidates, max_vertices, budget
        self.edge_ids = {frozenset(edge): i for i, edge in enumerate(graph.edges())}
        self.copies = {}
        self.seen = set()
        self.best = ()
        self.best_mask = 0

    def mask(self, copy):
        if self.edge_mode:
            return sum(1 << self.edge_ids[edge] for edge in copy.edges)
        return sum(1 << v for v in copy.vertices)

    def consider(self, copies):
        mask = 0
        for copy in copies:
            resources = self.mask(copy)
            if resources & mask:
                raise RuntimeError('Internal error: overlapping packing witnesses.')
            mask |= resources
        if (len(copies), -mask.bit_count()) > (len(self.best), -self.best_mask.bit_count()):
            self.best, self.best_mask = tuple(copies), mask
        if len(self.best) == self.upper_bound:
            raise _OptimalFound

    def add(self, copy):
        self.budget.check()
        if self.max_vertices is not None and len(copy.vertices) > self.max_vertices:
            return
        edge_mask = sum(1 << self.edge_ids[edge] for edge in copy.edges)
        if edge_mask in self.seen:
            return
        validate_subdivision(self.graph, copy)
        self.seen.add(edge_mask)
        mask = self.mask(copy)
        dominated = False
        for old in list(self.copies):
            self.budget.check()
            if old & mask == old:
                dominated = True
                break
        if not dominated:
            for old in list(self.copies):
                self.budget.check()
                if old & mask == mask:
                    del self.copies[old]
            self.copies[mask] = copy
            if not mask & self.best_mask:
                self.consider(self.best + (copy,))
            else:
                # A smaller replacement can free resources for later copies.
                replacement = tuple(copy if self.mask(c) & mask == mask else c for c in self.best)
                self.consider(replacement)
        if self.max_candidates is not None and len(self.seen) >= self.max_candidates:
            raise _LimitReached('max_candidates')


def _seed_candidates(graph, pool, rounds, seed):
    rng = random.Random(seed)
    for _ in range(rounds):
        pool.budget.check()
        edges = list(graph.edges())
        rng.shuffle(edges)
        residual = nx.Graph()
        residual.add_edges_from(edges)
        while _resource_bound(residual, pool.edge_mode):
            pool.budget.check()
            planar, certificate = nx.check_planarity(residual, counterexample=True)
            pool.budget.check()
            if planar:
                break
            copy = _certificate_copy(certificate)
            if copy is None:
                break  # Try other seeds; exhaustive routing is still required.
            pool.add(copy)
            if pool.edge_mode:
                residual.remove_edges_from(tuple(edge) for edge in copy.edges)
            else:
                residual.remove_nodes_from(copy.vertices)


def _pack_pool(pool):
    """Exact packing of the current pool, interrupted only by the time budget."""
    budget = pool.budget
    budget.check()
    masks = sorted(pool.copies, key=lambda m: (m.bit_count(), m))
    users = {}
    for i, mask in enumerate(masks):
        budget.check()
        for resource in _bits(mask):
            users[resource] = users.get(resource, 0) | (1 << i)
    conflicts = []
    for mask in masks:
        budget.check()
        conflict = 0
        for resource in _bits(mask):
            conflict |= users[resource]
        conflicts.append(conflict)
    components, remaining = [], (1 << len(masks)) - 1
    while remaining:
        frontier, component = remaining & -remaining, 0
        while frontier:
            budget.check()
            component |= frontier
            remaining &= ~frontier
            adjacent = 0
            for v in _bits(frontier):
                adjacent |= conflicts[v]
            frontier = adjacent & remaining
        components.append(component)
    bests = []
    for component in components:
        active, chosen = component, ()
        while active:
            budget.check()
            v = min(_bits(active), key=lambda i: ((conflicts[i] & active).bit_count(),
                                                   masks[i].bit_count(), i))
            chosen += (v,)
            active &= ~conflicts[v]
        bests.append(chosen)

    def update():
        pool.consider(tuple(pool.copies[masks[i]] for chosen in bests for i in chosen))

    update()
    for component_index, component in enumerate(components):
        stack = [(component, ())]
        while stack:
            budget.check()
            budget.packing_nodes += 1
            active, chosen = stack.pop()
            if len(chosen) > len(bests[component_index]):
                bests[component_index] = chosen
                update()
            needed = len(bests[component_index]) - len(chosen)
            if active.bit_count() <= needed:
                continue
            resources, smallest = 0, math.inf
            for v in _bits(active):
                resources |= masks[v]
                smallest = min(smallest, masks[v].bit_count())
            if resources.bit_count() // smallest <= needed:
                continue
            if _clique_cover_bound(active, conflicts, needed) <= needed:
                continue
            v = max(_bits(active), key=lambda i: (conflicts[i] & active).bit_count())
            stack.append((active & ~(1 << v), chosen))
            stack.append((active & ~conflicts[v], chosen + (v,)))
    return True


def _solve(graph, *, edge_mode, time_limit=30.0, max_candidates=1000,
           max_subdivision_vertices=None, max_enumeration_nodes=None,
           seed_rounds=4, seed=0, flow_pruning=True):
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
        raise ValueError('time_limit must be finite and nonnegative, or None.')
    for name, value in [('max_candidates', max_candidates),
                        ('max_enumeration_nodes', max_enumeration_nodes),
                        ('max_subdivision_vertices', max_subdivision_vertices)]:
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'{name} must be a positive integer or None.')
    if max_subdivision_vertices is not None and max_subdivision_vertices < 6:
        raise ValueError('max_subdivision_vertices must be at least six.')
    if type(seed_rounds) is not int or seed_rounds < 0:
        raise ValueError('seed_rounds must be a nonnegative integer.')
    budget = _Budget(time_limit, max_enumeration_nodes)
    labels, neighbors = _normalize_graph(graph)
    host = nx.Graph()
    host.add_nodes_from(range(len(labels)))
    host.add_edges_from((v, u) for v, ns in enumerate(neighbors) for u in ns if v < u)
    pool = _Pool(host, edge_mode, _resource_bound(host, edge_mode),
                 max_candidates, max_subdivision_vertices, budget)
    enumeration_complete = pool_optimal = False
    reason = 'exhausted'
    try:
        if pool.upper_bound == 0:
            raise _OptimalFound
        blocks = []
        for vertices in nx.biconnected_components(host):
            budget.check()
            block = host.subgraph(vertices).copy()
            if not _resource_bound(block, edge_mode):
                continue
            if not nx.check_planarity(block)[0]:
                blocks.append(block)
        relevant = nx.Graph()
        for block in blocks:
            relevant.add_edges_from(block.edges())
        pool.upper_bound = min(pool.upper_bound, _resource_bound(relevant, edge_mode))
        if not blocks:
            enumeration_complete = pool_optimal = True
            raise _OptimalFound
        # Subdividing exactly one edge of K3,3 creates an odd cycle. Hence a
        # bipartite host without a literal copy needs at least two new vertices.
        minima = [6 if _has_literal_copy(block, budget) else
                  8 if nx.is_bipartite(block) else 7 for block in blocks]
        pool.upper_bound = min(pool.upper_bound,
                               _resource_bound(relevant, edge_mode, min(minima)),
                               sum(_resource_bound(b, edge_mode, m) for b, m in zip(blocks, minima)))
        _seed_candidates(relevant, pool, seed_rounds, seed)
        last_packed = 0
        for block in sorted(blocks, key=lambda b: (len(b), min(b))):
            for copy in _enumerate_block(block, max_subdivision_vertices, flow_pruning, budget):
                pool.add(copy)
                if len(pool.seen) - last_packed >= 32:
                    _pack_pool(pool)
                    last_packed = len(pool.seen)
        enumeration_complete = (max_subdivision_vertices is None or
                                max_subdivision_vertices >= max(map(len, blocks)))
        if not enumeration_complete:
            reason = 'max_subdivision_vertices'
    except _LimitReached as exc:
        reason = str(exc)
    except _OptimalFound:
        reason = 'global_bound_met'

    if len(pool.best) < pool.upper_bound:
        budget.packing_phase = True
        try:
            pool_optimal = _pack_pool(pool)
        except _LimitReached as exc:
            reason = str(exc)
        except _OptimalFound:
            reason = 'global_bound_met'
        if enumeration_complete:
            pool.upper_bound = min(pool.upper_bound, len(pool.copies))
            if pool_optimal:
                pool.upper_bound = len(pool.best)
                reason = 'exhausted'
    if len(pool.best) == pool.upper_bound:
        pool_optimal = True
    decoded = tuple(K33Subdivision(tuple(labels[v] for v in c.left),
                                   tuple(labels[v] for v in c.right),
                                   tuple(tuple(labels[v] for v in p) for p in c.paths))
                    for c in pool.best)
    for copy in decoded:
        validate_subdivision(graph, copy)
    return SubdivisionPackingResult(decoded, pool.upper_bound, enumeration_complete,
                                    pool_optimal, len(pool.seen), len(pool.copies),
                                    budget.enumeration_nodes, budget.packing_nodes, reason,
                                    round(time.perf_counter() - budget.started, 6))


def maximum_vertex_disjoint_k33_subdivisions(graph, **settings):
    """No shared vertices, including path interiors. Check result.optimal.

    Limits: time_limit=30 seconds (20% reserved for packing), max_candidates=1000.
    Set both to None for
    exhaustive search. Optional max_subdivision_vertices and
    max_enumeration_nodes bound candidate generation only. seed_rounds=4,
    seed=0, and flow_pruning=True control heuristics and necessary flow tests.
    """
    return _solve(graph, edge_mode=False, **settings)


def maximum_edge_disjoint_k33_subdivisions(graph, **settings):
    """Shared vertices allowed between copies, but no shared original edges.

    Interiors within each individual copy remain vertex-disjoint. Settings
    and certification semantics match the vertex-disjoint solver.
    """
    return _solve(graph, edge_mode=True, **settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bracket', nargs=4, type=int)
    source.add_argument('--edges-json', type=Path)
    parser.add_argument('--mode', choices=('vertex', 'edge', 'both'), default='both')
    parser.add_argument('--time-limit', type=float, default=30.0,
                        help='Seconds per solver; 0 disables the time limit.')
    parser.add_argument('--max-candidates', type=int, default=1000,
                        help='Unique subdivisions per solver; 0 disables this limit.')
    parser.add_argument('--max-subdivision-vertices', type=int)
    parser.add_argument('--max-enumeration-nodes', type=int)
    parser.add_argument('--seed-rounds', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-flow-pruning', action='store_true')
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
        for mode, solve in [('vertex', maximum_vertex_disjoint_k33_subdivisions),
                            ('edge', maximum_edge_disjoint_k33_subdivisions)]:
            if args.mode not in (mode, 'both'):
                continue
            result = solve(graph, time_limit=args.time_limit or None,
                           max_candidates=args.max_candidates or None,
                           max_subdivision_vertices=args.max_subdivision_vertices,
                           max_enumeration_nodes=args.max_enumeration_nodes,
                           seed_rounds=args.seed_rounds, seed=args.seed,
                           flow_pruning=not args.no_flow_pruning)
            output[mode] = dict(count=result.count, lower_bound=result.lower_bound,
                                upper_bound=result.upper_bound, optimal=result.optimal,
                                enumeration_complete=result.enumeration_complete,
                                candidate_pool_optimal=result.candidate_pool_optimal,
                                candidates_found=result.candidates_found,
                                search_candidates=result.search_candidates,
                                enumeration_nodes=result.enumeration_nodes,
                                packing_nodes=result.packing_nodes, stop_reason=result.stop_reason,
                                elapsed_seconds=result.elapsed_seconds,
                                copies=[dict(left=c.left, right=c.right, paths=c.paths)
                                        for c in result.copies])
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
