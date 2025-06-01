import unittest

from fcn.manual.credit_scoring import forward


class CreditScoringTest(unittest.TestCase):

    def test_reliable_borrower_is_approved(self):
        _, _, y_raw, y = forward((0.9, 0.2, 0.8))
        self.assertEqual(y, 1)
        self.assertGreater(y_raw, 0)

    def test_risky_borrower_is_declined(self):
        _, _, y_raw, y = forward((0.5, 0.7, 0.3))
        self.assertEqual(y, 0)
        self.assertLessEqual(y_raw, 0)

    def test_returns_two_analyst_opinions(self):
        h_raw, h, _, _ = forward((0.9, 0.2, 0.8))
        self.assertEqual(h_raw.shape, (2,))
        self.assertEqual(h.shape, (2,))


if __name__ == "__main__":
    unittest.main()