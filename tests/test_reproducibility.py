import unittest

from fcn.data.synthetic import make_sum_dataset


class ReproducibilityTest(unittest.TestCase):

    def test_same_seed_produces_same_dataset(self):
        x1, y1 = make_sum_dataset(n=128, seed=42)
        x2, y2 = make_sum_dataset(n=128, seed=42)
        self.assertTrue((x1 == x2).all())
        self.assertTrue((y1 == y2).all())

    def test_different_seeds_produce_different_datasets(self):
        x1, _ = make_sum_dataset(n=128, seed=1)
        x2, _ = make_sum_dataset(n=128, seed=2)
        self.assertFalse((x1 == x2).all())


if __name__ == "__main__":
    unittest.main()