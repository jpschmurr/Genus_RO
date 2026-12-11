# Genus_RO

## Exact packing of K3,3 subgraphs

[k33_packing.py](./k33_packing.py) provides two distinct exact solvers:

```python
from k33_packing import maximum_vertex_disjoint_k33, maximum_edge_disjoint_k33

# graph can be an adjacency dictionary or a simple undirected NetworkX graph.
vertex_result = maximum_vertex_disjoint_k33(graph)
edge_result = maximum_edge_disjoint_k33(graph)
print(vertex_result.count, edge_result.count)
for copy in edge_result.copies:
    print(copy.left, copy.right)  # Three vertices on each side; all nine cross-edges exist.
```

The vertex solver forbids shared vertices. The edge solver permits shared
vertices but forbids shared edges. These are literal subgraphs, not subdivisions
or minors, and need not be induced: extra edges on the six vertices are allowed.
Only the nine cross-edges belong to a selected copy. Directed graphs,
multigraphs, self-loops, and malformed adjacency dictionaries are rejected.

Each solver enumerates copies using common-neighbor triples, then runs exact
branch-and-bound over compatible partial packings. It uses a greedy lower
bound, resource-count and conflict-clique-cover upper bounds, and independent
conflict components. The returned count is optimal when the call finishes;
there is no time limit or heuristic cutoff. Enumeration can itself be large
on dense graphs, and the packing search can take exponential time. Results
include witness copies, candidate counts, and the number of search nodes.

For graphs of maximum degree at most five, both answers must agree: two
edge-disjoint K3,3 copies sharing a vertex require six distinct incident edges.
This includes the four-regular billiard graphs.

Run both versions on a bracket:

```sh
python k33_packing.py --bracket 1 1 2 20
```

For an arbitrary graph, use `--edges-json graph.json` with a JSON object such
as `{"nodes": [0, 1, 2], "edges": [[0, 1], [1, 2]]}`. The optional `nodes`
list preserves isolated vertices. Node labels in this format must be JSON
scalars; Python callers can use arbitrary hashable labels. `--mode vertex`
or `--mode edge` selects one solver; the default is `both`. Output is JSON.

```sh
python -m unittest discover -s tests -p test_k33_packing.py -v
```

## Packing K3,3 subdivisions

[k33_subdivision_packing.py](./k33_subdivision_packing.py) searches for six
branch vertices joined by nine internally vertex-disjoint paths. It provides
separate vertex-disjoint and edge-disjoint packing solvers:

```python
from k33_subdivision_packing import (
    maximum_vertex_disjoint_k33_subdivisions,
    maximum_edge_disjoint_k33_subdivisions,
    validate_subdivision,
)

result = maximum_vertex_disjoint_k33_subdivisions(graph, time_limit=30)
print(result.lower_bound, result.upper_bound, result.optimal)
for copy in result.copies:
    validate_subdivision(graph, copy)
    print(copy.left, copy.right, copy.paths)
```

Input accepts the same simple undirected graphs and adjacency dictionaries as
the literal-copy solvers. Literal copies count as subdivisions with nine
one-edge paths. A witness stores paths in row-major order: each left branch
vertex to each right branch vertex. Paths use original host vertex labels;
extra host edges are ignored. The validator checks endpoints, simplicity,
host edges, and disjoint interiors. All returned witnesses are validated.

Vertex mode forbids all shared vertices, including path interiors. Edge mode
forbids shared original edges but allows shared vertices between different
copies. These optima can differ even in degree-four graphs: two subdivisions
can share an internal vertex, each using two incident edges.

The implementation skips planar biconnected components, compresses degree-two
chains while retaining parallel alternatives and original resources, and seeds
candidates from randomized Kuratowski certificates. A K5 certificate is never
treated as evidence that K3,3 subdivisions are absent. Systematic routing
backtracks over branch choices and paths, with shortest-path size bounds and
necessary vertex-capacity flow checks. The abstract branch bipartition is not
restricted to the host's bipartition. Paths with short estimated completion
length are explored first; longer alternatives remain eligible.

Candidate packing uses resource bit masks, dominance elimination, independent
conflict components, greedy lower bounds, and branch-and-bound with variable
candidate sizes. It periodically optimizes the growing candidate pool. Global
upper bounds use vertex/edge counts, branch capacities, and block bounds.
Without literal copies, subdivisions need at least seven vertices; in a
bipartite host they need at least eight.

Defaults are **30 seconds and 1,000 distinct subdivision edge sets per solver**.
The time limit is cooperative: individual NetworkX calls, preprocessing units,
and final witness validation can run beyond the deadline. Twenty percent of
the time is reserved for packing the generated candidates. An incomplete
search returns certified lower/upper bounds and `optimal=False`, rather than
claiming a maximum or absence. `candidate_pool_optimal=True` only certifies
packing of retained candidates; `optimal=True` certifies the global result.
Full enumeration is unnecessary if a witness packing meets a global bound.

For exhaustive search, pass `time_limit=None, max_candidates=None`, and leave
`max_subdivision_vertices` and `max_enumeration_nodes` unset. Runtime and memory
can be exponential. A candidate-size or enumeration-node cap limits candidate
generation, so its result generally remains a lower bound. `seed_rounds=0`
disables heuristic seeding; `flow_pruning=False` disables the optional fan tests.

```sh
python k33_subdivision_packing.py --bracket 1 1 2 10 --mode both --time-limit 30
python k33_subdivision_packing.py --edges-json graph.json --mode vertex --time-limit 0 --max-candidates 0
python -m unittest discover -s tests -p "test_k33*.py" -v
```

For the CLI, zero disables the time/candidate limit (unlike the Python API,
where `time_limit=0` means an immediate timeout). Both modes get independent
budgets. Other CLI controls are `--max-subdivision-vertices`,
`--max-enumeration-nodes`, `--seed-rounds`, `--seed`, and `--no-flow-pruning`.
JSON output includes bounds, certification flags, stop reason, search counts,
and all nine paths of every selected subdivision.

## Four-entry brackets without parallel sides

[generate_nonparallel_brackets.py](./generate_nonparallel_brackets.py) enumerates
all ordered brackets with entries from 1 through 32 (1,048,576 candidates):

```sh
python generate_nonparallel_brackets.py
```

It rejects odd sums. For each even-sum bracket it sets `n = sum(bracket) / 2`
and computes `[s_1,s_2,s_3,s_4] = [0,-a_1,-a_1-a_2,-a_1-a_2-a_3] mod n`.
Any repeated slope rejects the bracket. This interprets the tracing recurrence
as applying for `i = 1,2,3`. `--start-entry 2` instead traces with `a_2,a_3,a_4`,
matching the existing graph builder's starting-side convention; the rejection
decision is identical. Slopes are integer residues in units of `pi/n`.

Survivors are saved in `nonparallel_brackets.csv`, with separate numeric
columns `a_1,a_2,a_3,a_4,n,s_1,s_2,s_3,s_4`. Counts and rejection percentages
are saved in `nonparallel_brackets_summary.csv`. The overall rejection rate
includes odd sums; the summary also reports parallel-side rejection rates
among even-sum candidates and among all candidates.

Ordered brackets are retained without symmetry or common-factor reduction.
No additional convexity or connectivity constraints are applied. Change
`--max-entry` to choose another enumeration box, and choose new `--output`
and `--summary-output` paths for another run; existing files are protected.

```sh
python -m unittest discover -s tests -p test_generate_nonparallel_brackets.py -v
```

## Simulated annealing over four-entry billiard brackets

To minimize genus for the **first 1,000 rows** of the surviving-bracket CSV:

```sh
python anneal_bracket_csv.py
```

[anneal_bracket_csv.py](./anneal_bracket_csv.py) uses NumPy and Numba to compile
the single-vertex-swap annealing loop. Defaults are 5 restarts, 20,000 proposals
per restart, temperatures 2.0 down to 0.01, and seed 0 independently for each
bracket. It stops early only at genus 0. Its NumPy RNG differs from the Python
RNG in the original runner, so identical seeds do not give identical proposals
across the two engines. The first run includes compilation time.

Results are written incrementally, in source order, to
`nonparallel_first1000_annealing.csv`; `nonparallel_first1000_summary.csv` records
the settings, genus distribution, and count/percentage whose lowest observed
genus is at least 2. Each result includes the source row, bracket, lowest genus,
face counts, and best rotation. Every saved rotation is verified by the original
genus counter. These values are upper bounds on minimum genus: results at 2 or
higher are candidates, not proofs of minimum genus at least 2.

Use `--input`, `--limit`, `--iterations`, `--restarts`, `--seed`, `--output`, and
`--summary` to configure another batch. Existing outputs are protected. Selected
rows are not deduplicated or skipped; a disconnected graph causes an explicit
error rather than an invalid application of the connected-graph genus formula.

To scrutinize the **first 100 results whose lowest observed genus is >= 2**:

```sh
python refine_bracket_candidates.py
```

[refine_bracket_candidates.py](./refine_bracket_candidates.py) reads the previous
1,000-row results in order, filters on `lowest_genus >= 2`, and selects the first
100 qualifying rows. Each receives 20 fresh random restarts of 500,000 proposals
(10 million proposals, 100 times the original budget), cooling from 2.0 to 0.001.
Four worker processes run independent brackets concurrently. The seed for each
bracket is `20261122 + source_row`; stopping early is allowed only at genus 0.

The original CSV is preserved. The intensive-run CSV
`nonparallel_first100_ge2_intensive.csv` records the old genus, new-run genus,
and best genus across both runs, together with a verified best rotation and
original source-row identifier. `nonparallel_first100_ge2_intensive_summary.csv`
records improvements, genus distributions, and remaining candidates at genus
2 or higher. Failure to find a lower genus does not certify a minimum.
The runner accepts `--input`, `--limit`, `--workers`, `--iterations`, `--restarts`,
`--seed`, `--initial-temp`, `--final-temp`, `--output`, and `--summary`.

To give the 14 remaining **exactly genus-2** candidates another 10-fold increase
in budget (100 million proposals per bracket), use the exact-genus filter:

```sh
python refine_bracket_candidates.py --input nonparallel_first100_ge2_intensive.csv --candidate-genus 2 --limit 14 --iterations 5000000 --restarts 20 --seed 20261123 --workers 4 --output nonparallel_14_genus2_deep.csv --summary nonparallel_14_genus2_deep_summary.csv
```

This preserves the best embedding across both runs and records the selection
rule in the summary. Omitting `--candidate-genus` retains the default `>= 2`
selection rule. Choose new output paths when repeating a completed run.

[simulated_annealing_brackets.py](./simulated_annealing_brackets.py) searches
rotation systems for orientable, cellular embeddings of genus **exactly 2**.
It uses the existing graph builder and face counter. The environment needs
`networkx` and `matplotlib`, which the graph builder imports.

Run a reproducible batch of 20 automatically generated brackets:

```sh
python simulated_annealing_brackets.py
```

Choose brackets explicitly (repeat `--bracket`), or enlarge the generated batch:

```sh
python simulated_annealing_brackets.py --bracket 1 1 1 5 --bracket 1 2 3 4 --output chosen_brackets.csv
python simulated_annealing_brackets.py --max-entry 10 --max-sum 30 --limit 100 --iterations 100000 --restarts 10 --seed 42 --output larger_search.csv
```

The default objective is `abs(genus - 2)`: a genus-0 or genus-1 embedding is
not counted as success. To search for graphs whose **minimum** genus might be
2, minimize genus across all restarts instead:

```sh
python simulated_annealing_brackets.py --objective minimum --iterations 100000 --restarts 10 --output minimum_candidates.csv
```

In minimum mode, `minimum_genus_2_candidate` means the best observed genus
was 2; `lower_genus_found` rules out minimum genus 2. Annealing does not prove
minimality or nonexistence. Exact mode stops when it finds genus 2. Minimum
mode stops early only at genus 0, and also saves any genus-2 witness visited.

Each restart starts from a fresh random rotation and geometrically cools from
`--initial-temp` (default 2) to `--final-temp` (default 0.01). A move swaps two
neighbors at one vertex. Improvements and ties are accepted; worsening moves
are accepted with probability `exp(-energy_change / temperature)`.
The default budget is 20,000 proposals per restart and 5 restarts. The same
seed is used independently for each bracket, allowing individual reproduction.

Generated brackets have positive entries and even sums. They are enumerated
in increasing sum, modulo cyclic shifts and reversal; arbitrary permutations
are preserved. `--limit 0` searches every eligible bracket within the bounds.
Disconnected graphs and graphs with `floor((E - V + 1) / 2) < 2` are omitted
from generation and reported as skipped/impossible when explicitly supplied.
As in the existing builder, repeated edges are merged, so four entries do not
always give degree four. Results include the actual vertex degrees. Brackets
are not deduplicated by graph isomorphism or restricted to convex polygons.

Results are flushed after each bracket to a new CSV (default
`genus_2_annealing.csv`). Use a new `--output` path for another experiment;
existing files are not overwritten. Each row records the settings, status,
best genus, lowest genus visited, search statistics, face distribution, best
rotation system, and any genus-2 rotation system. Lists and dictionaries in
CSV cells use JSON; convert rotation dictionary keys back to integers when
loading them. A failed search is reported as inconclusive.

Run the focused tests with:

```sh
python -m unittest discover -s tests -p test_simulated_annealing_brackets.py
```
