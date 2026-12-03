import csv
import itertools
import tempfile
import unittest
from pathlib import Path

from generate_nonparallel_brackets import generate, slope_angles


class NonparallelBracketTests(unittest.TestCase):
    def test_known_slopes_and_repeated_directions(self):
        self.assertEqual(slope_angles((1, 2, 4, 3)), (5, [0, 4, 2, 3]))
        self.assertEqual(slope_angles((1, 2, 3, 4)), (5, [0, 4, 2, 4]))
        self.assertEqual(slope_angles((1, 1, 1, 1)), (2, [0, 1, 0, 1]))
        self.assertEqual(slope_angles((1, 2, 4, 3), 2), (5, [0, 3, 4, 1]))

    def test_invalid_brackets(self):
        for bracket in ((1, 2, 3), (0, 1, 1, 2), (1, 1, 1, 2), (1.5, 1, 1, 2.5)):
            with self.subTest(bracket=bracket), self.assertRaises(ValueError):
                slope_angles(bracket)

    def test_index_conventions_and_independent_partial_sum_criterion(self):
        for bracket in itertools.product(range(1, 7), repeat=4):
            if sum(bracket) % 2:
                continue
            n, slopes = slope_angles(bracket)
            repeated = len(set(slopes)) < 4
            self.assertEqual(repeated, len(set(slope_angles(bracket, 2)[1])) < 4)
            # Equal boundary directions iff an intervening sum is 0 mod n.
            independent = any(sum(bracket[i:j]) % n == 0
                              for i in range(3) for j in range(i + 1, 4))
            self.assertEqual(repeated, independent)

    def test_csv_survivors_accounting_and_existing_file_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "survivors.csv"
            summary_path = Path(directory) / "summary.csv"
            summary = generate(4, output, summary_path)
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            with summary_path.open(newline="") as stream:
                saved_summary = next(csv.DictReader(stream))
            self.assertEqual(summary["total_tested"], 256)
            self.assertEqual(summary["odd_sum_rejected"], 128)
            self.assertEqual(summary["even_sum_eligible"], 128)
            self.assertEqual(summary["survivors"], len(rows))
            self.assertEqual(int(saved_summary["survivors"]), len(rows))
            self.assertEqual(summary["total_rejected"] + len(rows), 256)
            self.assertEqual(summary["rejected_percent_of_all"],
                             100 * (256 - len(rows)) / 256)
            for row in rows:
                bracket = tuple(int(row[f"a_{i}"]) for i in range(1, 5))
                n, slopes = slope_angles(bracket)
                self.assertEqual(int(row["n"]), n)
                self.assertEqual([int(row[f"s_{i}"]) for i in range(1, 5)], slopes)
                self.assertEqual(len(set(slopes)), 4)
            original = output.read_bytes()
            with self.assertRaises(FileExistsError):
                generate(4, output, summary_path)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
