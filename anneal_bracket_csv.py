"""Minimize genus for an ordered batch from a nonparallel-bracket CSV.

Uses NumPy and Numba to compile the single-vertex-swap Metropolis search.
Every saved rotation is checked with the project's original genus counter.
"""

import argparse
import csv
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
from numba import njit

from simulated_annealing_brackets import bracket_graph, is_connected
from Billiards_Experiment.face_and_genus_counting_functions import (
    face_length_counts,
    genus_from_rotation,
)


def encode_graph(adj):
    """Encode directed edges and each vertex's cyclic order as integer arrays."""
    vertices = sorted(adj)
    darts = [(v, u) for v in vertices for u in adj[v]]
    index = {dart: i for i, dart in enumerate(darts)}
    alpha = np.array([index[u, v] for v, u in darts], dtype=np.int64)
    offsets = np.zeros(len(vertices) + 1, dtype=np.int64)
    for i, v in enumerate(vertices):
        offsets[i + 1] = offsets[i] + len(adj[v])
    return vertices, darts, alpha, offsets


@njit
def update_vertex(order, sigma, start, stop):
    for pos in range(start, stop - 1):
        sigma[order[pos]] = order[pos + 1]
    sigma[order[stop - 1]] = order[start]


@njit
def count_encoded_faces(sigma, alpha, visited, stamp):
    faces = 0
    for dart in range(len(alpha)):
        if visited[dart] == stamp:
            continue
        faces += 1
        current = dart
        while visited[current] != stamp:
            visited[current] = stamp
            current = sigma[alpha[current]]
    return faces


@njit
def anneal_encoded(alpha, offsets, iterations, restarts, initial_temp, final_temp, seed):
    """Minimize g using five independent starts by default; stop only at g=0.

    The RNG is Numba's seeded NumPy RNG, separate from the Python reference
    implementation's RNG. Equal seeds reproduce this engine's runs, not the
    reference engine's individual proposals.
    """
    np.random.seed(seed)
    vertices = len(offsets) - 1
    edges = len(alpha) // 2
    mutable = np.array([v for v in range(vertices) if offsets[v + 1] - offsets[v] >= 3])
    sigma = np.empty(len(alpha), dtype=np.int64)
    visited = np.zeros(len(alpha), dtype=np.int64)
    best_order = np.arange(len(alpha), dtype=np.int64)
    best_genus = edges + 1
    evaluations = steps = accepted = uphill = 0
    completed = 0
    log_initial, log_final = math.log(initial_temp), math.log(final_temp)
    temperatures = np.empty(iterations)
    for step in range(iterations):
        fraction = step / max(1, iterations - 1)
        temperatures[step] = math.exp(log_initial * (1 - fraction) + log_final * fraction)

    for restart in range(restarts):
        completed += 1
        order = np.arange(len(alpha), dtype=np.int64)
        for v in range(vertices):
            start, stop = offsets[v], offsets[v + 1]
            np.random.shuffle(order[start:stop])
            update_vertex(order, sigma, start, stop)
        evaluations += 1
        faces = count_encoded_faces(sigma, alpha, visited, evaluations)
        current_genus = (2 - vertices + edges - faces) // 2
        if current_genus < best_genus:
            best_genus = current_genus
            best_order = order.copy()
        if best_genus == 0 or len(mutable) == 0:
            break
        for step in range(iterations):
            v = mutable[np.random.randint(len(mutable))]
            start, stop = offsets[v], offsets[v + 1]
            degree = stop - start
            i = np.random.randint(degree)
            j = np.random.randint(degree - 1)
            if j >= i:
                j += 1
            i += start
            j += start
            order[i], order[j] = order[j], order[i]
            update_vertex(order, sigma, start, stop)
            evaluations += 1
            steps += 1
            faces = count_encoded_faces(sigma, alpha, visited, evaluations)
            candidate_genus = (2 - vertices + edges - faces) // 2
            delta = candidate_genus - current_genus
            if delta <= 0 or np.random.random() < math.exp(-delta / temperatures[step]):
                current_genus = candidate_genus
                accepted += 1
                if delta > 0:
                    uphill += 1
                if current_genus < best_genus:
                    best_genus = current_genus
                    best_order = order.copy()
            else:
                order[i], order[j] = order[j], order[i]
                update_vertex(order, sigma, start, stop)
            if best_genus == 0:
                break
        if best_genus == 0:
            break
    return best_genus, best_order, completed, steps, evaluations, accepted, uphill


def search_bracket(bracket, *, iterations=20000, restarts=5,
                   initial_temp=2.0, final_temp=0.01, seed=0):
    if iterations < 1 or restarts < 1 or not 0 <= seed < 2**32:
        raise ValueError('Positive iterations/restarts and a 32-bit unsigned seed are required.')
    if not (math.isfinite(initial_temp) and math.isfinite(final_temp)
            and 0 < final_temp <= initial_temp):
        raise ValueError('Temperatures must be finite, with 0 < final <= initial.')
    adj = bracket_graph(bracket)
    if not is_connected(adj):
        raise ValueError(f'Disconnected graph for bracket {bracket}; genus is not evaluated.')
    vertices, darts, alpha, offsets = encode_graph(adj)
    start = time.perf_counter()
    genus, order, completed, steps, evaluations, accepted, uphill = anneal_encoded(
        alpha, offsets, iterations, restarts, initial_temp, final_temp, seed)
    rotation = {v: [darts[int(d)][1] for d in order[offsets[i]:offsets[i + 1]]]
                for i, v in enumerate(vertices)}
    if any(sorted(rotation[v]) != sorted(adj[v]) for v in vertices):
        raise RuntimeError('Search produced an invalid rotation.')
    reference_genus = genus_from_rotation(rotation, adj)
    if genus != reference_genus:
        raise RuntimeError(f'Compiled/reference genus mismatch: {genus} != {reference_genus}')
    faces = face_length_counts(rotation, adj)
    return dict(
        lowest_genus=genus, genus_ge_2=int(genus >= 2),
        status='candidate_genus_ge_2' if genus >= 2 else 'lower_genus_found',
        vertices=len(adj), edges=len(darts) // 2, faces=sum(faces.values()),
        face_distribution=json.dumps(faces, sort_keys=True),
        best_rotation=json.dumps(rotation, sort_keys=True),
        restarts_completed=completed, proposals=steps, evaluations=evaluations,
        accepted_moves=accepted, uphill_moves_accepted=uphill,
        elapsed_seconds=round(time.perf_counter() - start, 6),
    )


def run_batch(input_path, output_path, summary_path, limit=1000, **settings):
    if limit < 1:
        raise ValueError('limit must be positive.')
    input_path, output_path, summary_path = map(Path, (input_path, output_path, summary_path))
    if len({p.resolve() for p in (input_path, output_path, summary_path)}) != 3:
        raise ValueError('Input, results, and summary paths must be different.')
    for path in (output_path, summary_path):
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(newline='', encoding='utf-8') as stream:
        rows = list(itertools.islice(csv.DictReader(stream), limit))
    if len(rows) != limit:
        raise ValueError(f'Requested {limit} rows but only {len(rows)} are available.')
    brackets = [tuple(int(row[f'a_{i}']) for i in range(1, 5)) for row in rows]
    # Validate every selected graph before writing partial results.
    for bracket in brackets:
        if not is_connected(bracket_graph(bracket)):
            raise ValueError(f'Disconnected graph for bracket {bracket}.')

    counts = Counter()
    start = time.perf_counter()
    with output_path.open('x', newline='', encoding='utf-8') as stream:
        writer = None
        for row_index, bracket in enumerate(brackets, 1):
            result = search_bracket(bracket, **settings)
            record = dict(source_row=row_index, **{f'a_{i}': a for i, a in enumerate(bracket, 1)},
                          n=sum(bracket) // 2, objective='minimum', engine='numba_numpy_rng',
                          **settings, **result)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            stream.flush()
            counts[result['lowest_genus']] += 1
            if row_index == 1 or row_index % 25 == 0 or row_index == limit:
                candidates = sum(count for genus, count in counts.items() if genus >= 2)
                print(f'{row_index}/{limit} complete; {candidates} with lowest genus >= 2; '
                      f'{time.perf_counter() - start:.1f}s elapsed', flush=True)
    candidates = sum(count for genus, count in counts.items() if genus >= 2)
    summary = dict(input_file=str(input_path.resolve()), first_source_row=1,
                   brackets_processed=len(rows), objective='minimum',
                   engine='numba_numpy_rng', **settings,
                   lowest_genus_ge_2_count=candidates,
                   lowest_genus_ge_2_percent=100 * candidates / len(rows),
                   genus_distribution=json.dumps(dict(sorted(counts.items()))),
                   elapsed_seconds=round(time.perf_counter() - start, 6),
                   interpretation='Heuristic upper bounds; true minimum genus is not certified.')
    with summary_path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('nonparallel_brackets.csv'))
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--iterations', type=int, default=20000)
    parser.add_argument('--restarts', type=int, default=5)
    parser.add_argument('--initial-temp', type=float, default=2.0)
    parser.add_argument('--final-temp', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('nonparallel_first1000_annealing.csv'))
    parser.add_argument('--summary', type=Path, default=Path('nonparallel_first1000_summary.csv'))
    args = parser.parse_args()
    try:
        summary = run_batch(args.input, args.output, args.summary, args.limit,
                            iterations=args.iterations, restarts=args.restarts,
                            initial_temp=args.initial_temp, final_temp=args.final_temp,
                            seed=args.seed)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
