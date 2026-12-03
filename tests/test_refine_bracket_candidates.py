import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from refine_bracket_candidates import refine_one, select_candidates
from simulated_annealing_brackets import bracket_graph, genus_from_rotation


class RefinementTests(unittest.TestCase):
    def test_selection_filters_before_limiting_and_keeps_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.csv'
            path.write_text('source_row,lowest_genus\n1,1\n2,3\n3,1\n4,2\n5,4\n')
            self.assertEqual([r['source_row'] for r in select_candidates(path, 2)], ['2', '4'])
            self.assertEqual([r['source_row'] for r in select_candidates(path, 1, 2)], ['4'])
            with self.assertRaises(ValueError):
                select_candidates(path, 2, 2)

    def test_worse_new_run_retains_previous_verified_embedding(self):
        import json
        adj = bracket_graph((1, 2, 3, 4))
        rotation = {v: neighbors[:] for v, neighbors in adj.items()}
        genus = int(genus_from_rotation(rotation, adj))
        previous = dict(source_row='12', lowest_genus=str(genus), best_rotation=json.dumps(rotation),
                        proposals='100000', seed='0', a_1='1', a_2='2', a_3='3', a_4='4')
        settings = dict(iterations=100, restarts=2, initial_temp=2.0, final_temp=0.01, seed=50)
        new = dict(lowest_genus=genus + 1, genus_ge_2=1, status='candidate_genus_ge_2',
                   best_rotation='unused', proposals=200)
        with patch('refine_bracket_candidates.search_bracket', return_value=new) as search:
            result = refine_one((1, previous, settings))
        self.assertEqual(result['new_run_lowest_genus'], genus + 1)
        self.assertEqual(result['lowest_genus'], genus)
        self.assertEqual(result['best_rotation'], previous['best_rotation'])
        self.assertEqual(result['best_rotation_origin'], 'previous_run')
        self.assertEqual(result['improved'], 0)
        self.assertEqual(search.call_args.kwargs['seed'], 62)
        self.assertEqual(settings['seed'], 50)


if __name__ == '__main__':
    unittest.main()
