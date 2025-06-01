import unittest

from fcn.data.synthetic import make_sum_dataset
from fcn.models.linear import LinearRegressor
from fcn.training.trainer import train


class TrainerTest(unittest.TestCase):

    def test_loss_decreases_over_epochs(self):
        model = LinearRegressor()
        x, y = make_sum_dataset(n=128)
        history = train(model, x, y, epochs=60, lr=0.01)
        self.assertLess(history[-1], history[0])

    def test_history_length_matches_epoch_count(self):
        model = LinearRegressor()
        x, y = make_sum_dataset(n=64)
        history = train(model, x, y, epochs=20)
        self.assertEqual(len(history), 20)


if __name__ == "__main__":
    unittest.main()