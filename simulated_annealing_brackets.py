"""Search four-entry billiard brackets for orientable genus-2 embeddings.

Run with --help for batch controls. The default objective is abs(genus - 2).
The minimum objective searches for low-genus embeddings, without certifying
that the smallest genus found is the graph's minimum genus.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

from Billiards_Experiment.face_and_genus_counting_functions import (
    face_length_counts,
    genus_from_rotation,
)
from Billiards_Experiment.graph_generation_functions import make_billiard_graph_integers


def canonical_bracket(bracket):
    """Identify cyclic shifts and reversals, preserving other entry orders."""
    b = tuple(bracket)
    reverse = b[::-1]
    return min(sequence[i:] + sequence[:i]
               for sequence in (b, reverse) for i in range(4))


def bracket_graph(bracket):
    if len(bracket) != 4 or any(type(x) is not int or x <= 0 for x in bracket):
        raise ValueError("A bracket must contain exactly four positive integers.")
    if sum(bracket) % 2:
        raise ValueError("A four-entry bracket must have an even sum.")
    # Sort to make seeded runs independent of adjacency construction order.
    return {v: sorted(neighbors)
            for v, neighbors in make_billiard_graph_integers(list(bracket)).items()}


def is_connected(adj):
    seen = set()
    pending = [next(iter(adj))]
    while pending:
        v = pending.pop()
        if v not in seen:
            seen.add(v)
            pending.extend(u for u in adj[v] if u not in seen)
    return len(seen) == len(adj)


def genus_upper_bound(adj):
    """For a connected graph, 2g <= E - V + 1 (at least one face)."""
    edges = sum(map(len, adj.values())) // 2
    return (edges - len(adj) + 1) // 2


def generate_brackets(max_entry=6, max_sum=24, limit=20):
    """Yield small brackets first, modulo cyclic shifts and reversal only.

    Include graphs with collapsed duplicate edges, as in the existing builder,
    but omit disconnected graphs and those whose genus upper bound is below 2.
    Different brackets can still give isomorphic graphs.
    """
    emitted = 0
    for total in range(4, min(max_sum, 4 * max_entry) + 1, 2):
        for a in range(1, min(max_entry, total - 3) + 1):
            for b in range(a, min(max_entry, total - a - 2) + 1):
                for c in range(a, min(max_entry, total - a - b - 1) + 1):
                    d = total - a - b - c
                    bracket = (a, b, c, d)
                    if not a <= d <= max_entry or canonical_bracket(bracket) != bracket:
                        continue
                    adj = bracket_graph(bracket)
                    if not is_connected(adj) or genus_upper_bound(adj) < 2:
                        continue
                    yield bracket
                    emitted += 1
                    if limit and emitted >= limit:
                        return


def anneal(adj, *, iterations=20000, restarts=5, initial_temp=2.0,
           final_temp=0.01, seed=0, objective="exact"):
    """Random single-vertex swaps with Metropolis acceptance and cooling.

    Each restart cools geometrically from initial_temp to final_temp. Exact
    mode stops at genus 2; minimum mode completes all restarts unless genus 0
    is found, and retains a separate genus-2 witness whenever one is visited.
    """
    if iterations < 1 or restarts < 1:
        raise ValueError("Iterations and restarts must be positive.")
    if not (math.isfinite(initial_temp) and math.isfinite(final_temp)
            and 0 < final_temp <= initial_temp):
        raise ValueError("Temperatures must be finite, with 0 < final <= initial.")
    if objective not in ("exact", "minimum"):
        raise ValueError("Objective must be 'exact' or 'minimum'.")
    if not is_connected(adj):
        raise ValueError("The genus formula requires a connected graph.")

    rng = random.Random(seed)
    mutable_vertices = [v for v in adj if len(adj[v]) >= 3]
    best_rotation = None
    witness = None
    best_energy = math.inf
    best_genus = math.inf
    lowest_seen = math.inf
    evaluations = accepted = uphill_accepted = steps = 0

    def energy(genus):
        return abs(genus - 2) if objective == "exact" else genus

    def observe(rotation, genus):
        nonlocal best_rotation, best_energy, best_genus, lowest_seen, witness
        lowest_seen = min(lowest_seen, genus)
        if energy(genus) < best_energy:
            best_energy, best_genus = energy(genus), genus
            best_rotation = {v: neighbors[:] for v, neighbors in rotation.items()}
        if genus == 2 and witness is None:
            witness = {v: neighbors[:] for v, neighbors in rotation.items()}

    for restart in range(1, restarts + 1):
        current = {v: neighbors[:] for v, neighbors in adj.items()}
        for neighbors in current.values():
            rng.shuffle(neighbors)
        current_genus = genus_from_rotation(current, adj)
        evaluations += 1
        observe(current, current_genus)
        if best_energy == 0 or not mutable_vertices:
            break
        for step in range(iterations):
            fraction = step / max(1, iterations - 1)
            temperature = math.exp(
                math.log(initial_temp) * (1 - fraction) + math.log(final_temp) * fraction
            )
            v = rng.choice(mutable_vertices)
            i, j = rng.sample(range(len(current[v])), 2)
            current[v][i], current[v][j] = current[v][j], current[v][i]
            candidate_genus = genus_from_rotation(current, adj)
            evaluations += 1
            steps += 1
            observe(current, candidate_genus)
            delta = energy(candidate_genus) - energy(current_genus)
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current_genus = candidate_genus
                accepted += 1
                uphill_accepted += int(delta > 0)
            else:
                # Restore the rejected move; stored witnesses are deep copies.
                current[v][i], current[v][j] = current[v][j], current[v][i]
            if best_energy == 0:
                break
        if best_energy == 0:
            break

    return {
        "best_genus": int(best_genus),
        "lowest_genus_seen": int(lowest_seen),
        "best_rotation": best_rotation,
        "genus_2_rotation": witness,
        "restarts_completed": restart,
        "steps": steps,
        "evaluations": evaluations,
        "accepted_moves": accepted,
        "uphill_moves_accepted": uphill_accepted,
    }


FIELDS = [
    "bracket", "status", "objective", "seed", "vertices", "edges", "degrees",
    "iterations_per_restart", "requested_restarts", "initial_temp", "final_temp",
    "best_genus", "lowest_genus_seen", "restarts_completed", "steps", "evaluations",
    "accepted_moves", "uphill_moves_accepted", "faces", "face_distribution",
    "best_rotation", "genus_2_rotation", "elapsed_seconds",
]


def run_bracket(bracket, **settings):
    start = time.perf_counter()
    adj = bracket_graph(bracket)
    record = {
        "bracket": list(bracket), "objective": settings["objective"],
        "seed": settings["seed"], "vertices": len(adj),
        "edges": sum(map(len, adj.values())) // 2,
        "degrees": sorted({len(neighbors) for neighbors in adj.values()}),
        "iterations_per_restart": settings["iterations"],
        "requested_restarts": settings["restarts"],
        "initial_temp": settings["initial_temp"], "final_temp": settings["final_temp"],
    }
    if not is_connected(adj):
        record["status"] = "skipped_disconnected"
    elif genus_upper_bound(adj) < 2:
        record["status"] = "genus_2_impossible_by_upper_bound"
    else:
        result = anneal(adj, **settings)
        record.update(result)
        faces = face_length_counts(result["best_rotation"], adj)
        record["faces"] = sum(faces.values())
        record["face_distribution"] = faces
        if settings["objective"] == "minimum":
            genus = result["best_genus"]
            record["status"] = ("lower_genus_found" if genus < 2 else
                                "minimum_genus_2_candidate" if genus == 2 else
                                "search_inconclusive")
        else:
            record["status"] = ("genus_2_found" if result["genus_2_rotation"] is not None
                                else "search_inconclusive")
    record["elapsed_seconds"] = round(time.perf_counter() - start, 6)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bracket", type=int, nargs=4, action="append",
                        help="Four positive integers; repeat for multiple brackets.")
    parser.add_argument("--max-entry", type=int, default=6,
                        help="Largest automatically generated entry (default: 6).")
    parser.add_argument("--max-sum", type=int, default=24)
    parser.add_argument("--limit", type=int, default=20,
                        help="Maximum generated brackets; 0 means all (default: 20).")
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--initial-temp", type=float, default=2.0)
    parser.add_argument("--final-temp", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--objective", choices=("exact", "minimum"), default="exact")
    parser.add_argument("--output", type=Path, default=Path("genus_2_annealing.csv"),
                        help="New CSV path (existing files are never overwritten).")
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.restarts < 1:
        parser.error("--iterations and --restarts must be positive")
    if args.max_entry < 1 or args.max_sum < 4 or args.limit < 0:
        parser.error("--max-entry >= 1, --max-sum >= 4, and --limit >= 0 are required")
    if not (math.isfinite(args.initial_temp) and math.isfinite(args.final_temp)
            and 0 < args.final_temp <= args.initial_temp):
        parser.error("temperatures must be finite, with 0 < final <= initial")
    if args.bracket:
        try:
            for bracket in args.bracket:
                bracket_graph(bracket)
        except ValueError as exc:
            parser.error(str(exc))
        brackets = list(dict.fromkeys(tuple(b) for b in args.bracket))
    else:
        brackets = list(generate_brackets(args.max_entry, args.max_sum, args.limit))
    if not brackets:
        parser.error("No eligible brackets; increase --max-entry or --max-sum.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output = args.output.open("x", newline="", encoding="utf-8")
    except FileExistsError:
        parser.error(f"Output already exists: {args.output}; choose a new --output path.")
    print(f"Searching {len(brackets)} brackets; objective={args.objective}.", flush=True)
    print("Found embeddings are witnesses; minimum genus is not certified.", flush=True)
    found = 0
    with output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for index, bracket in enumerate(brackets, 1):
            print(f"[{index}/{len(brackets)}] {list(bracket)} ...", flush=True)
            record = run_bracket(
                bracket, iterations=args.iterations, restarts=args.restarts,
                initial_temp=args.initial_temp, final_temp=args.final_temp,
                seed=args.seed, objective=args.objective,
            )
            found += int(record.get("genus_2_rotation") is not None)
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list))
                             else v for k, v in record.items()})
            output.flush()
            print(f"  {record['status']}; best genus={record.get('best_genus', 'n/a')}; "
                  f"{record['elapsed_seconds']:.2f}s", flush=True)
    print(f"Saved {args.output.resolve()}; {found} brackets have genus-2 witnesses.")


if __name__ == "__main__":
    main()
