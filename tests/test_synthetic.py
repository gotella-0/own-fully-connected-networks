import unittest

import torch

from fcn.data.synthetic import make_difference_dataset, make_sum_dataset


class SyntheticDataTest(unittest.TestCase):

    def test_sum_dataset_shapes(self):
        x, y = make_sum_dataset()
        self.assertEqual(x.shape, (5000, 2))
        self.assertEqual(y.shape, (5000, 1))

    def test_sum_dataset_feature_range(self):
        x, _ = make_sum_dataset()
        self.assertGreaterEqual(x.min().item(), -100.0)
        self.assertLessEqual(x.max().item(), 100.0)

    def test_sum_target_follows_formula(self):
        x, y = make_sum_dataset(n=64)
        expected = x[:, 0] + 0.5 * x[:, 1] + 2
        self.assertTrue(torch.allclose(y[:, 0], expected, atol=1e-5))

    def test_difference_target_follows_formula(self):
        x, y = make_difference_dataset(n=64)
        expected = x[:, 0] - x[:, 1]
        self.assertTrue(torch.allclose(y[:, 0], expected, atol=1e-5))


if __name__ == "__main__":
    unittest.main()