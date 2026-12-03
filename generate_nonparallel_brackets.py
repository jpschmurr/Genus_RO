"""Enumerate ordered positive four-entry brackets and reject repeated slopes.

The default box 1 <= a_i <= 32 contains 32**4 = 1,048,576 brackets.
Only even sums are eligible. Slopes are residues modulo n = sum(bracket)/2,
in units of pi/n, so equal residues represent parallel side directions.
No convexity, coprimality, cyclic-equivalence, or graph-connectivity filter
is imposed: this implements only the requested parity and slope conditions.
"""

import argparse
import csv
import itertools
import time
from pathlib import Path


def slope_angles(bracket, start_entry=1):
    """Return n and four slopes, starting at zero.

    start_entry=1 applies a_1, a_2, a_3; start_entry=2 applies a_2, a_3,
    a_4 (the existing graph builder's starting-side convention). Both give
    the same repeated-slope decision because sum(bracket) = 2*n.
    """
    if len(bracket) != 4 or any(type(a) is not int or a <= 0 for a in bracket):
        raise ValueError("A bracket must contain four positive integers.")
    if sum(bracket) % 2:
        raise ValueError("A bracket must have an even sum.")
    if start_entry not in (1, 2):
        raise ValueError("start_entry must be 1 or 2.")
    n = sum(bracket) // 2
    slopes = [0]
    for a in bracket[start_entry - 1:start_entry + 2]:
        slopes.append((slopes[-1] - a) % n)
    return n, slopes


def generate(max_entry, output, summary_output, start_entry=1):
    """Stream all survivors to CSV and write a one-row accounting CSV.

    Odd sums count as rejected among all tested brackets. Repeated slopes
    are counted only among even-sum brackets, avoiding double counting.
    """
    if type(max_entry) is not int or max_entry < 1:
        raise ValueError("max_entry must be a positive integer.")
    if start_entry not in (1, 2):
        raise ValueError("start_entry must be 1 or 2.")
    output, summary_output = Path(output), Path(summary_output)
    if output.resolve() == summary_output.resolve():
        raise ValueError("Survivor and summary CSV paths must be different.")
    for path in (output, summary_output):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    odd = parallel = survivors = 0
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["a_1", "a_2", "a_3", "a_4", "n", "s_1", "s_2", "s_3", "s_4"])
        for bracket in itertools.product(range(1, max_entry + 1), repeat=4):
            if sum(bracket) % 2:
                odd += 1
                continue
            n, slopes = slope_angles(bracket, start_entry)
            if len(set(slopes)) < 4:
                parallel += 1
                continue
            writer.writerow((*bracket, n, *slopes))
            survivors += 1

    tested = max_entry ** 4
    eligible = tested - odd
    rejected = odd + parallel
    summary = {
        "min_entry": 1,
        "max_entry": max_entry,
        "start_entry": start_entry,
        "total_tested": tested,
        "odd_sum_rejected": odd,
        "even_sum_eligible": eligible,
        "parallel_rejected": parallel,
        "survivors": survivors,
        "total_rejected": rejected,
        "rejected_percent_of_all": 100 * rejected / tested,
        "parallel_rejected_percent_of_eligible": 100 * parallel / eligible,
        "parallel_rejected_percent_of_all": 100 * parallel / tested,
        "elapsed_seconds": round(time.perf_counter() - start, 6),
    }
    with summary_output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-entry", type=int, default=32)
    parser.add_argument("--start-entry", type=int, choices=(1, 2), default=1,
                        help="First a_i used after s_1=0 (default: 1).")
    parser.add_argument("--output", type=Path, default=Path("nonparallel_brackets.csv"))
    parser.add_argument("--summary-output", type=Path,
                        default=Path("nonparallel_brackets_summary.csv"))
    args = parser.parse_args(argv)
    try:
        summary = generate(args.max_entry, args.output, args.summary_output, args.start_entry)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for name, value in summary.items():
        print(f"{name}: {value}")
    print(f"Surviving brackets: {args.output.resolve()}")
    print(f"Rejection summary: {args.summary_output.resolve()}")


if __name__ == "__main__":
    main()
