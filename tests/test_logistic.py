"""Unit tests of the logistic regression pieces in toolkit/logistic.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import unittest

import numpy as np

from toolkit.logistic import sigmoid


###############################################################################
#                                    TESTS                                    #
###############################################################################

########################### SIGMOID ############################

class TestSigmoid(unittest.TestCase):
    """Checks the squeezing of scores into probabilities."""

    def test_zero_gives_one_half(self) -> None:
        self.assertEqual(sigmoid(0), 0.5)

    def test_hand_computed_value(self) -> None:
        # e^(-ln 3) = 1/3, so the result is 1 / (1 + 1/3) = 3/4.
        self.assertAlmostEqual(sigmoid(math.log(3)), 0.75)

    def test_large_scores_get_close_to_one_and_zero(self) -> None:
        self.assertAlmostEqual(sigmoid(20), 1.0, places=6)
        self.assertAlmostEqual(sigmoid(-20), 0.0, places=6)

    def test_results_stay_between_zero_and_one(self) -> None:
        results = sigmoid(np.linspace(-10, 10, 41))
        self.assertTrue(np.all(results > 0))
        self.assertTrue(np.all(results < 1))

    def test_larger_score_gives_larger_probability(self) -> None:
        results = sigmoid(np.linspace(-10, 10, 41))
        self.assertTrue(np.all(np.diff(results) > 0))

    def test_opposite_scores_give_complementary_probabilities(self) -> None:
        for score in (0.5, 2, 7):
            with self.subTest(score=score):
                self.assertAlmostEqual(
                    sigmoid(-score), 1 - sigmoid(score)
                )

    def test_slope_is_sigmoid_times_one_minus_sigmoid(self) -> None:
        # The derivative used to find the gradient, checked numerically:
        # the rise over a tiny step around the score.
        step = 1e-6
        for score in (-3, 0, 1.5):
            with self.subTest(score=score):
                slope = (sigmoid(score + step) - sigmoid(score - step)) / (
                    2 * step
                )
                expected = sigmoid(score) * (1 - sigmoid(score))
                self.assertAlmostEqual(slope, expected, places=6)

    def test_array_is_computed_element_by_element(self) -> None:
        results = sigmoid(np.array([[-1.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(results.shape, (2, 2))
        self.assertAlmostEqual(results[0, 1], 0.5)
        self.assertAlmostEqual(results[0, 0], 1 - results[1, 1])

    def test_input_is_not_modified(self) -> None:
        scores = np.array([-1.0, 0.0, 1.0])
        sigmoid(scores)
        self.assertEqual(scores.tolist(), [-1.0, 0.0, 1.0])


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
