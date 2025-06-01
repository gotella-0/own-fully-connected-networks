import unittest

import torch
import torch.nn as nn

from fcn.models.linear import LinearRegressor


class LinearModelTest(unittest.TestCase):

    def test_forward_pass_shape(self):
        model = LinearRegressor()
        out = model(torch.rand(8, 2))
        self.assertEqual(out.shape, (8, 1))

    def test_architecture_has_two_linear_layers(self):
        model = LinearRegressor()
        self.assertIsInstance(model.hidden, nn.Linear)
        self.assertIsInstance(model.out, nn.Linear)

    def test_all_parameters_are_trainable(self):
        model = LinearRegressor()
        self.assertTrue(all(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()