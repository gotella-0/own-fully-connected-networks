import unittest

from fcn.manual.antifraud import forward


class AntifraudTest(unittest.TestCase):

    def test_clean_registration_is_allowed(self):
        _, _, y_raw, y = forward((0.1, 0.1, 0.1, 1.0))
        self.assertEqual(y, 0)
        self.assertLessEqual(y_raw, 0)

    def test_suspicious_registration_is_blocked(self):
        _, _, y_raw, y = forward((1.0, 1.0, 1.0, 0.0))
        self.assertEqual(y, 1)
        self.assertGreater(y_raw, 0)

    def test_returns_two_scanner_opinions(self):
        h_raw, h, _, _ = forward((1.0, 1.0, 1.0, 0.0))
        self.assertEqual(h_raw.shape, (2,))
        self.assertEqual(h.shape, (2,))


if __name__ == "__main__":
    unittest.main()