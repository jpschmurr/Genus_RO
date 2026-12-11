"""Independently traverse saved rotation systems and check Euler genus."""

import csv
import json
import sys

from simulated_annealing_brackets import bracket_graph


def verify(path):
    checked = below = above = unsupported = 0
    with open(path, newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        m = int(row['m'])
        if row['status'] == 'unsupported_odd_sum':
            assert m % 2 == 1
            unsupported += 1
            continue
        adj = bracket_graph((1, 1, 2, m))
        rotation = {int(v): ns for v, ns in json.loads(row['best_rotation']).items()}
        assert set(rotation) == set(adj)
        assert all(sorted(rotation[v]) == adj[v] for v in adj)
        unseen = {(v, u) for v in adj for u in adj[v]}
        sizes = []
        while unseen:
            start = next(iter(unseen))
            dart, length = start, 0
            while dart in unseen:
                unseen.remove(dart)
                v, u = dart
                cycle = rotation[u]
                dart = (u, cycle[(cycle.index(v) + 1) % len(cycle)])
                length += 1
            assert dart == start
            sizes.append(length)
        vertices = len(adj)
        edges = sum(map(len, adj.values())) // 2
        faces = len(sizes)
        genus = (2 - vertices + edges - faces) / 2
        assert genus == int(row['lowest_genus'])
        assert faces == int(row['faces'])
        assert vertices == int(row['vertices']) and edges == int(row['edges'])
        assert sum(sizes) == 2 * edges
        assert {int(k): v for k, v in json.loads(row['face_distribution']).items()} == {
            size: sizes.count(size) for size in set(sizes)}
        assert int(row['predicted_genus']) == (m + 4) // 6
        checked += 1
        below += genus < (m + 4) // 6
        above += genus > (m + 4) // 6
    return dict(file=path, embeddings_verified=checked, below_prediction=below,
                above_prediction=above, matching_prediction=checked - below - above,
                unsupported_odd_sum=unsupported)


if __name__ == '__main__':
    for path in sys.argv[1:]:
        print(json.dumps(verify(path)), flush=True)
