"""Unit tests of the logistic regression pieces in toolkit/logistic.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import unittest

import numpy as np
import pandas as pd

from toolkit.logistic import predict_houses, predict_probabilities, sigmoid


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


#################### PREDICT PROBABILITIES #####################

# Ann flies well (Flying 100 is 2 spreads above the mean), Bob brews well
# (Potions 7 is 2 spreads above), Cid's Flying is missing and his Potions
# is the mean: both count as 0. Gryffindor only looks at Flying, Slytherin
# only at Potions, and Hufflepuff gives everyone sigmoid(ln 3) = 0.75.
# The houses are not sorted: the columns must follow the model.
STUDENTS = pd.DataFrame(
    {
        "Name": ["Ann", "Bob", "Cid"],
        "Flying": [100.0, -100.0, None],
        "Potions": [4.0, 7.0, 5.0],
    },
    index=[10, 11, 12],
)
MODEL = {
    "features": ["Flying", "Potions"],
    "scaling": {
        "Flying": {"mean": 0.0, "std": 50.0},
        "Potions": {"mean": 5.0, "std": 1.0},
    },
    "weights": {
        "Gryffindor": [0.0, 1.0, 0.0],
        "Slytherin": [0.0, 0.0, 1.0],
        "Hufflepuff": [math.log(3), 0.0, 0.0],
    },
}


class TestPredictProbabilities(unittest.TestCase):
    """Checks the probability given by each house's model to each student."""

    def test_one_row_per_student_one_column_per_house(self) -> None:
        probabilities = predict_probabilities(STUDENTS, MODEL)
        self.assertEqual(probabilities.shape, (3, 3))

    def test_columns_follow_the_order_of_the_model(self) -> None:
        probabilities = predict_probabilities(STUDENTS, MODEL)
        self.assertEqual(
            probabilities.columns.tolist(),
            ["Gryffindor", "Slytherin", "Hufflepuff"],
        )

    def test_keeps_the_index_of_the_dataset(self) -> None:
        probabilities = predict_probabilities(STUDENTS, MODEL)
        self.assertEqual(probabilities.index.tolist(), [10, 11, 12])

    def test_hand_computed_values(self) -> None:
        probabilities = predict_probabilities(STUDENTS, MODEL)
        # Ann: Flying 100 -> (100 - 0) / 50 = 2, so z = 2 for Gryffindor;
        # Potions 4 -> (4 - 5) / 1 = -1, so z = -1 for Slytherin.
        self.assertAlmostEqual(
            probabilities.loc[10, "Gryffindor"], 1 / (1 + math.exp(-2))
        )
        self.assertAlmostEqual(
            probabilities.loc[10, "Slytherin"], 1 / (1 + math.exp(1))
        )
        self.assertAlmostEqual(probabilities.loc[10, "Hufflepuff"], 0.75)

    def test_missing_score_counts_as_the_mean(self) -> None:
        # Cid: a missing Flying and a mean Potions both give z = 0.
        probabilities = predict_probabilities(STUDENTS, MODEL)
        self.assertAlmostEqual(probabilities.loc[12, "Gryffindor"], 0.5)
        self.assertAlmostEqual(probabilities.loc[12, "Slytherin"], 0.5)

    def test_uses_the_scaling_of_the_model(self) -> None:
        # Ann alone has no spread of her own: same answer as in the group.
        alone = predict_probabilities(STUDENTS.loc[[10]], MODEL)
        together = predict_probabilities(STUDENTS, MODEL)
        self.assertEqual(alone.loc[10].tolist(), together.loc[10].tolist())

    def test_rows_do_not_have_to_add_up_to_one(self) -> None:
        # One-vs-all: each house's model answers on its own.
        probabilities = predict_probabilities(STUDENTS, MODEL)
        self.assertAlmostEqual(probabilities.loc[12].sum(), 1.75)

    def test_probabilities_stay_between_zero_and_one(self) -> None:
        values = predict_probabilities(STUDENTS, MODEL).to_numpy()
        self.assertTrue(np.all(values > 0))
        self.assertTrue(np.all(values < 1))

    def test_missing_feature_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            predict_probabilities(STUDENTS.drop(columns="Potions"), MODEL)

    def test_dataset_is_not_modified(self) -> None:
        students = STUDENTS.copy()
        predict_probabilities(students, MODEL)
        pd.testing.assert_frame_equal(students, STUDENTS)


######################## PREDICT HOUSES ########################

class TestPredictHouses(unittest.TestCase):
    """Checks the choice of the most confident house for each student."""

    def test_picks_the_most_confident_house(self) -> None:
        # Ann: Gryffindor 0.88; Bob: Slytherin 0.88; Cid: Hufflepuff 0.75.
        self.assertEqual(
            predict_houses(STUDENTS, MODEL),
            ["Gryffindor", "Slytherin", "Hufflepuff"],
        )

    def test_returns_a_list_of_house_names(self) -> None:
        houses = predict_houses(STUDENTS, MODEL)
        self.assertIsInstance(houses, list)
        self.assertTrue(all(isinstance(house, str) for house in houses))

    def test_follows_the_order_of_the_dataset(self) -> None:
        reversed_students = STUDENTS.iloc[::-1]
        self.assertEqual(
            predict_houses(reversed_students, MODEL),
            ["Hufflepuff", "Slytherin", "Gryffindor"],
        )

    def test_agrees_with_the_highest_probability(self) -> None:
        probabilities = predict_probabilities(STUDENTS, MODEL)
        expected = [row.idxmax() for _, row in probabilities.iterrows()]
        self.assertEqual(predict_houses(STUDENTS, MODEL), expected)

    def test_empty_dataset_gives_no_house(self) -> None:
        self.assertEqual(predict_houses(STUDENTS.iloc[:0], MODEL), [])

    def test_missing_feature_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            predict_houses(STUDENTS.drop(columns="Flying"), MODEL)


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
