import unittest

import torch

from fcn.training.metrics import evaluate


class MetricsTest(unittest.TestCase):

    def test_perfect_prediction_gives_zero_error(self):
        y = torch.tensor([[3.0], [5.0], [7.0]])
        metrics = evaluate(y, y)
        self.assertEqual(metrics["MSE"], 0.0)
        self.assertEqual(metrics["RMSE"], 0.0)
        self.assertEqual(metrics["MAE"], 0.0)
        self.assertEqual(metrics["MAPE"], 0.0)
        self.assertEqual(metrics["Accuracy"], 100.0)
        self.assertEqual(metrics["R2"], 1.0)

    def test_mape_tolerates_zero_targets(self):
        pred = torch.tensor([[0.1], [0.2]])
        y = torch.tensor([[0.0], [0.2]])
        metrics = evaluate(pred, y)
        self.assertGreaterEqual(metrics["MAPE"], 0.0)


if __name__ == "__main__":
    unittest.main()