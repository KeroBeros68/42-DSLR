"""Unit tests of the score preparation in toolkit/preprocessing.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import unittest

import numpy as np
import pandas as pd

from toolkit import stats
from toolkit.preprocessing import standardize


###############################################################################
#                                    TESTS                                    #
###############################################################################

######################### STANDARDIZE ##########################

class TestStandardize(unittest.TestCase):
    """Checks the centering, the scaling and the missing scores."""

    def test_distance_to_mean_in_spreads(self) -> None:
        result = standardize([1, 2, 3, 6], mean=2, spread=2)
        self.assertEqual(result.tolist(), [-0.5, 0.0, 0.5, 2.0])

    def test_uses_the_given_statistics_not_its_own(self) -> None:
        # A single score has no spread of its own: the training set's
        # statistics are what makes predicting one student possible.
        result = standardize([10], mean=4, spread=2)
        self.assertEqual(result.tolist(), [3.0])

    def test_own_statistics_give_mean_zero_and_spread_one(self) -> None:
        scores = [12, -3, 7.5, 40, 0.25, 18]
        result = standardize(scores, stats.mean(scores), stats.std(scores))
        self.assertAlmostEqual(stats.mean(result), 0.0)
        self.assertAlmostEqual(stats.std(result), 1.0)

    def test_missing_score_becomes_zero(self) -> None:
        result = standardize([1, math.nan, 3], mean=2, spread=1)
        self.assertEqual(result.tolist(), [-1.0, 0.0, 1.0])

    def test_real_zero_score_is_not_missing(self) -> None:
        # A score of 0 is a real score: only NaN means missing.
        result = standardize([0], mean=2, spread=1)
        self.assertEqual(result.tolist(), [-2.0])

    def test_accepts_a_pandas_column(self) -> None:
        column = pd.Series([1, None, 3], index=[10, 11, 12])
        result = standardize(column, mean=2, spread=1)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.tolist(), [-1.0, 0.0, 1.0])

    def test_input_is_not_modified(self) -> None:
        column = pd.Series([1, None, 3])
        standardize(column, mean=2, spread=1)
        self.assertTrue(math.isnan(column[1]))
        self.assertEqual(column[0], 1)

    def test_empty_gives_empty(self) -> None:
        self.assertEqual(standardize([], mean=0, spread=1).tolist(), [])

    def test_invalid_spread_raises(self) -> None:
        for spread in (0, -1, math.nan):
            with self.subTest(spread=spread):
                with self.assertRaises(ValueError):
                    standardize([1, 2], mean=0, spread=spread)


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
