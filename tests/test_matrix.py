import unittest
from xml.etree import ElementTree

from benchmark_matrix import matrix, svg


class MatrixTests(unittest.TestCase):
    def test_grid_size_and_determinism(self):
        first = matrix([101, 102], [0, 1, 2], [15, 30])
        self.assertEqual(first, matrix([101, 102], [0, 1, 2], [15, 30]))
        self.assertEqual(len(first["rows"]), 12)
        self.assertEqual([x["matrix_cells"] for x in first["summary"]], [6, 6])
        self.assertTrue(all(x["mean_model_rmse"] > 0 for x in first["summary"]))
        ElementTree.fromstring(svg(first["summary"]))

    def test_invalid_matrix(self):
        for args in [([], [0], [1]), ([1], [1], [1]), ([2], [1], [0]), ([2, 2], [1], [1])]:
            with self.assertRaises(ValueError):
                matrix(*args)
