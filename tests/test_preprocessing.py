"""Unit tests of the score preparation in toolkit/preprocessing.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import unittest

import numpy as np
import pandas as pd

from toolkit import stats
from toolkit.preprocessing import build_inputs, standardize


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


######################### BUILD INPUTS #########################

# Two courses on very different scales, a text column the model ignores,
# a missing score, and an index that does not start at 0.
STUDENTS = pd.DataFrame(
    {
        "Name": ["Ann", "Bob", "Cid"],
        "Flying": [100.0, -100.0, None],
        "Potions": [4.0, 6.0, 5.0],
    },
    index=[10, 11, 12],
)
SCALING = {
    "Flying": {"mean": 0.0, "std": 50.0},
    "Potions": {"mean": 5.0, "std": 1.0},
}


class TestBuildInputs(unittest.TestCase):
    """Checks the matrix X given to the model."""

    def test_shape_is_students_by_one_plus_features(self) -> None:
        inputs = build_inputs(STUDENTS, ["Flying", "Potions"], SCALING)
        self.assertEqual(inputs.shape, (3, 3))

    def test_first_column_is_all_ones(self) -> None:
        inputs = build_inputs(STUDENTS, ["Flying", "Potions"], SCALING)
        self.assertEqual(inputs[:, 0].tolist(), [1.0, 1.0, 1.0])

    def test_features_are_standardized_with_the_given_scaling(self) -> None:
        inputs = build_inputs(STUDENTS, ["Flying", "Potions"], SCALING)
        self.assertEqual(inputs[:, 1].tolist(), [2.0, -2.0, 0.0])
        self.assertEqual(inputs[:, 2].tolist(), [-1.0, 1.0, 0.0])

    def test_columns_follow_the_order_of_the_features(self) -> None:
        # The weights are matched by position: the order must be the
        # one asked for, not the one of the dataset.
        inputs = build_inputs(STUDENTS, ["Potions", "Flying"], SCALING)
        self.assertEqual(inputs[:, 1].tolist(), [-1.0, 1.0, 0.0])
        self.assertEqual(inputs[:, 2].tolist(), [2.0, -2.0, 0.0])

    def test_missing_score_becomes_zero(self) -> None:
        inputs = build_inputs(STUDENTS, ["Flying"], SCALING)
        self.assertEqual(inputs[2, 1], 0.0)
        self.assertFalse(np.isnan(inputs).any())

    def test_no_feature_leaves_only_the_ones(self) -> None:
        inputs = build_inputs(STUDENTS, [], SCALING)
        self.assertEqual(inputs.tolist(), [[1.0], [1.0], [1.0]])

    def test_no_student_gives_no_row(self) -> None:
        empty = STUDENTS.iloc[0:0]
        inputs = build_inputs(empty, ["Flying", "Potions"], SCALING)
        self.assertEqual(inputs.shape, (0, 3))

    def test_dataset_is_not_modified(self) -> None:
        students = STUDENTS.copy()
        build_inputs(students, ["Flying", "Potions"], SCALING)
        self.assertTrue(students.equals(STUDENTS))

    def test_missing_column_raises(self) -> None:
        with self.assertRaises(KeyError):
            build_inputs(STUDENTS, ["Charms"], {"Charms": SCALING["Flying"]})

    def test_missing_scaling_raises(self) -> None:
        with self.assertRaises(KeyError):
            build_inputs(STUDENTS, ["Flying"], {})


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
