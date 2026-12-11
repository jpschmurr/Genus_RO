"""Reproducible annealing experiment for g([1,1,2,m]) = (m+4)//6.

Uses the existing compiled minimum-genus search without target-based stopping.
Odd sums are recorded as unsupported by the project's bracket convention.
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from anneal_bracket_csv import search_bracket


def search_one(job):
    m, stage, iterations, restarts, initial_temp, final_temp = job
    settings = dict(iterations=iterations, restarts=restarts,
                    initial_temp=initial_temp, final_temp=final_temp,
                    seed=20261202 + 1000 * stage + m)
    result = search_bracket((1, 1, 2, m), **settings)
    return dict(m=m, bracket=json.dumps([1, 1, 2, m]),
                predicted_genus=(m + 4) // 6, stage=stage,
                **settings, **result)


def run_stage(pool, jobs, path):
    rows = []
    start = time.perf_counter()
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = None
        pending = {pool.submit(search_one, job): job[0] for job in jobs}
        for future in as_completed(pending):
            row = future.result()
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            print(f"Stage {row['stage']}: {len(rows)}/{len(jobs)}; m={row['m']}; "
                  f"predicted={row['predicted_genus']}, found={row['lowest_genus']}; "
                  f"{time.perf_counter() - start:.1f}s elapsed", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('results_112m_20261202'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--initial-only', action='store_true',
                        help='Run 10 million proposals per valid bracket without a deeper pass.')
    parser.add_argument('--summarize-existing', action='store_true',
                        help='Summarize completed CSV rows after an interrupted run.')
    args = parser.parse_args()
    started = time.perf_counter()
    if args.summarize_existing:
        initial, deep = [], []
        for filename, rows in [('initial.csv', initial), ('deep.csv', deep)]:
            path = args.output_dir / filename
            if not path.exists():
                continue
            with path.open(newline='', encoding='utf-8') as stream:
                for row in csv.DictReader(stream):
                    for key in ('m', 'stage', 'predicted_genus', 'lowest_genus',
                                'proposals', 'restarts_completed'):
                        row[key] = int(row[key])
                    rows.append(row)
        if sorted(row['m'] for row in initial) != list(range(14, 101, 2)):
            raise ValueError('A complete, unique first-pass result is required for every even m.')
    else:
        args.output_dir.mkdir(exist_ok=False)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            initial = run_stage(pool, [(m, 1, 500000, 20, 2.0, 0.001)
                                       for m in range(14, 101, 2)],
                                args.output_dir / 'initial.csv')
            mismatches = [row['m'] for row in initial
                          if row['lowest_genus'] != row['predicted_genus']]
            print(f'Initial mismatches: {sorted(mismatches)}', flush=True)
            deep = run_stage(pool, [(m, 2, 5000000, 20, 2.0, 0.0001)
                                    for m in sorted(mismatches)],
                             args.output_dir / 'deep.csv') if mismatches and not args.initial_only else []
    all_runs = initial + deep
    records = []
    for m in range(14, 101):
        runs = [row for row in all_runs if row['m'] == m]
        record = dict(m=m, bracket=json.dumps([1, 1, 2, m]),
                      predicted_genus=(m + 4) // 6, lowest_genus='',
                      status='unsupported_odd_sum', total_proposals=0,
                      total_restarts=0, best_stage='', best_rotation='',
                      vertices='', edges='', faces='', face_distribution='')
        if runs:
            best = min(runs, key=lambda row: row['lowest_genus'])
            observed, predicted = best['lowest_genus'], best['predicted_genus']
            record.update(lowest_genus=observed,
                          status=('matches_prediction' if observed == predicted else
                                  'counterexample_below_prediction' if observed < predicted else
                                  'unresolved_above_prediction'),
                          total_proposals=sum(row['proposals'] for row in runs),
                          total_restarts=sum(row['restarts_completed'] for row in runs),
                          best_stage=best['stage'],
                          **{key: best[key] for key in ('best_rotation', 'vertices',
                             'edges', 'faces', 'face_distribution')})
        records.append(record)
    with (args.output_dir / 'results.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(hypothesis='g([1,1,2,m]) = floor((m+4)/6)',
                   m_min=14, m_max=100, workers=args.workers,
                   tested=44, unsupported_odd_sum=43,
                   total_proposals=sum(row['total_proposals'] for row in records),
                   total_restarts=sum(row['total_restarts'] for row in records),
                   matches=[row['m'] for row in records if row['status'] == 'matches_prediction'],
                   below=[row['m'] for row in records if row['status'] == 'counterexample_below_prediction'],
                   above=[row['m'] for row in records if row['status'] == 'unresolved_above_prediction'],
                   seed_rule='20261202 + 1000*stage + m',
                   initial_settings=dict(iterations=500000, restarts=20,
                                         initial_temp=2.0, final_temp=0.001),
                   deep_settings=dict(iterations=5000000, restarts=20,
                                      initial_temp=2.0, final_temp=0.0001),
                   completed_deep_brackets=len(deep),
                   recovered_after_interruption=args.summarize_existing,
                   interruption_note=('Only completed CSV rows are included. Partial deeper '
                                      'searches were discarded and are not counted.'
                                      if args.summarize_existing else None),
                   elapsed_seconds=(None if args.summarize_existing else
                                    round(time.perf_counter() - started, 3)),
                   interpretation='Verified embedding genera are upper bounds. Matching does not '
                                  'prove minimality; an above-prediction result is inconclusive. '
                                  'A below-prediction embedding disproves the predicted minimum.')
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n',
                                                  encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
