import unittest

from fcn.activation import apply_step, step


class StepActivationTest(unittest.TestCase):

    def test_step_returns_one_for_positive_input(self):
        self.assertEqual(step(1e-9), 1)

    def test_step_returns_zero_for_negative_input(self):
        self.assertEqual(step(-1), 0)

    def test_step_returns_zero_for_zero_input(self):
        self.assertEqual(step(0), 0)

    def test_apply_step_vectorizes_activations(self):
        result = apply_step([-3.0, 0.0, 2.5])
        self.assertEqual(result.tolist(), [0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()