import unittest

from app import DEFAULT_UNKNOWN_THRESHOLD, is_prediction_uncertain


class PredictionAbstentionTests(unittest.TestCase):
    def test_confidence_below_default_threshold_is_uncertain(self):
        self.assertTrue(
            is_prediction_uncertain(
                DEFAULT_UNKNOWN_THRESHOLD - 0.01,
                DEFAULT_UNKNOWN_THRESHOLD,
            )
        )

    def test_confidence_at_threshold_is_accepted(self):
        self.assertFalse(
            is_prediction_uncertain(
                DEFAULT_UNKNOWN_THRESHOLD,
                DEFAULT_UNKNOWN_THRESHOLD,
            )
        )

    def test_invalid_confidence_and_threshold_are_rejected(self):
        for confidence, threshold in ((float("nan"), 0.55), (0.7, 1.1)):
            with self.subTest(confidence=confidence, threshold=threshold):
                with self.assertRaises(ValueError):
                    is_prediction_uncertain(confidence, threshold)


if __name__ == "__main__":
    unittest.main()
