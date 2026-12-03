"""Apply a larger minimum-genus SA budget to the first qualifying CSV rows."""

import argparse
import csv
import itertools
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from anneal_bracket_csv import (
    bracket_graph, face_length_counts, genus_from_rotation, search_bracket,
)


def select_candidates(input_path, limit, candidate_genus=None):
    if limit < 1:
        raise ValueError('limit must be positive.')
    if candidate_genus is not None and candidate_genus < 2:
        raise ValueError('candidate_genus must be at least 2.')
    with Path(input_path).open(newline='', encoding='utf-8') as stream:
        selected = list(itertools.islice(
            (row for row in csv.DictReader(stream)
             if (int(row['lowest_genus']) >= 2 if candidate_genus is None
                 else int(row['lowest_genus']) == candidate_genus)), limit))
    if len(selected) != limit:
        raise ValueError(f'Requested {limit} candidates, found only {len(selected)}.')
    return selected


def refine_one(job):
    rank, previous, settings = job
    bracket = tuple(int(previous[f'a_{i}']) for i in range(1, 5))
    adj = bracket_graph(bracket)
    previous_genus = int(previous['lowest_genus'])
    old_rotation = {int(v): neighbors for v, neighbors in json.loads(previous['best_rotation']).items()}
    if set(old_rotation) != set(adj) or any(sorted(old_rotation[v]) != adj[v] for v in adj):
        raise ValueError(f'Invalid previous rotation at source row {previous["source_row"]}.')
    if genus_from_rotation(old_rotation, adj) != previous_genus:
        raise ValueError(f'Previous genus/rotation mismatch at source row {previous["source_row"]}.')
    settings = dict(settings, seed=settings['seed'] + int(previous['source_row']))
    new = search_bracket(bracket, **settings)
    new_run_genus = new['lowest_genus']
    retained_previous = previous_genus < new_run_genus
    if retained_previous:
        faces = face_length_counts(old_rotation, adj)
        new.update(lowest_genus=previous_genus, genus_ge_2=1,
                   status='candidate_genus_ge_2', faces=sum(faces.values()),
                   face_distribution=json.dumps(faces, sort_keys=True),
                   best_rotation=previous['best_rotation'])
    return dict(
        candidate_rank=rank, source_row=int(previous['source_row']),
        **{f'a_{i}': a for i, a in enumerate(bracket, 1)}, n=sum(bracket) // 2,
        previous_lowest_genus=previous_genus, new_run_lowest_genus=new_run_genus,
        improved=int(new['lowest_genus'] < previous_genus),
        genus_reduction=previous_genus - new['lowest_genus'],
        best_rotation_origin='previous_run' if retained_previous else 'intensive_run',
        previous_proposals=int(previous['proposals']),
        previous_seed=int(previous['seed']),
        objective='minimum', engine='numba_numpy_rng', **settings, **new,
    )


def run_refinement(input_path, output_path, summary_path, *, limit=100, workers=4,
                   iterations=500000, restarts=20, initial_temp=2.0,
                   final_temp=0.001, seed=20261122, candidate_genus=None):
    if workers < 1:
        raise ValueError('workers must be positive.')
    input_path, output_path, summary_path = map(Path, (input_path, output_path, summary_path))
    if len({p.resolve() for p in (input_path, output_path, summary_path)}) != 3:
        raise ValueError('Input, results, and summary paths must be different.')
    for path in (output_path, summary_path):
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
    selected = select_candidates(input_path, limit, candidate_genus)
    settings = dict(iterations=iterations, restarts=restarts,
                    initial_temp=initial_temp, final_temp=final_temp, seed=seed)
    jobs = [(rank, row, settings) for rank, row in enumerate(selected, 1)]
    counts, previous_counts = Counter(), Counter()
    improved = below_two = proposals = 0
    start = time.perf_counter()
    print(f'Refining {limit} candidates with {workers} workers; '
          f'{restarts} restarts x {iterations:,} proposals per bracket.', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, output_path.open(
            'x', newline='', encoding='utf-8') as stream:
        writer = None
        # map preserves source order even if workers finish out of order.
        for rank, result in enumerate(pool.map(refine_one, jobs), 1):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            counts[result['lowest_genus']] += 1
            previous_counts[result['previous_lowest_genus']] += 1
            improved += result['improved']
            below_two += int(result['lowest_genus'] < 2)
            proposals += result['proposals']
            if rank == 1 or rank % 5 == 0 or rank == limit:
                print(f'{rank}/{limit} complete; {improved} improved; '
                      f'{below_two} now below genus 2; '
                      f'{time.perf_counter() - start:.1f}s elapsed', flush=True)
    summary = dict(
        input_file=str(input_path.resolve()),
        selection=('First rows with previous lowest_genus >= 2' if candidate_genus is None
                   else f'First rows with previous lowest_genus == {candidate_genus}'),
        brackets_processed=limit, workers=workers, iterations_per_restart=iterations,
        restarts=restarts, initial_temp=initial_temp, final_temp=final_temp,
        base_seed=seed, seed_rule='base_seed + original source_row',
        improved_count=improved, below_genus_2_count=below_two,
        remaining_genus_ge_2_count=limit - below_two,
        remaining_genus_ge_2_percent=100 * (limit - below_two) / limit,
        previous_genus_distribution=json.dumps(dict(sorted(previous_counts.items()))),
        refined_genus_distribution=json.dumps(dict(sorted(counts.items()))),
        total_new_proposals=proposals, elapsed_seconds=round(time.perf_counter() - start, 6),
        interpretation='Lowest verified genus across previous and intensive runs; minimum not certified.',
    )
    with summary_path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('nonparallel_first1000_annealing.csv'))
    parser.add_argument('--output', type=Path, default=Path('nonparallel_first100_ge2_intensive.csv'))
    parser.add_argument('--summary', type=Path, default=Path('nonparallel_first100_ge2_intensive_summary.csv'))
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--candidate-genus', type=int,
                        help='Select this exact previous lowest genus; default selects >= 2.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=500000)
    parser.add_argument('--restarts', type=int, default=20)
    parser.add_argument('--initial-temp', type=float, default=2.0)
    parser.add_argument('--final-temp', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=20261122)
    args = parser.parse_args()
    try:
        summary = run_refinement(args.input, args.output, args.summary, limit=args.limit,
                                 workers=args.workers, iterations=args.iterations,
                                 restarts=args.restarts, initial_temp=args.initial_temp,
                                 final_temp=args.final_temp, seed=args.seed,
                                 candidate_genus=args.candidate_genus)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
