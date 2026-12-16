"""Unit tests of the logistic regression pieces in toolkit/logistic.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import contextlib
import io
import math
import unittest

import numpy as np
import pandas as pd

from toolkit.logistic import (
    BATCHED_EPOCHS,
    COST_REPORTS,
    EPSILON,
    HOUSE_COLUMN,
    ITERATIONS,
    LEARNING_RATE,
    log_loss,
    predict_houses,
    predict_probabilities,
    sigmoid,
    train_model,
    train_one_house,
)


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


########################### LOG-LOSS ###########################

class TestLogLoss(unittest.TestCase):
    """Checks the cost, and that a sure answer never reaches log(0)."""

    def test_hand_computed_value(self) -> None:
        # The student of the house costs -log(0.8), the other -log(1 - 0.4).
        cost = log_loss(np.array([0.8, 0.4]), np.array([1.0, 0.0]))
        self.assertAlmostEqual(cost, -(math.log(0.8) + math.log(0.6)) / 2)

    def test_one_half_costs_log_two(self) -> None:
        # The untrained model (all weights at 0) answers 0.5 for everyone.
        cost = log_loss(np.full(4, 0.5), np.array([1.0, 0.0, 1.0, 0.0]))
        self.assertAlmostEqual(cost, math.log(2))

    def test_sure_and_right_costs_almost_nothing(self) -> None:
        # Without clipping: 0 * log(0) is NaN.
        cost = log_loss(np.array([1.0, 0.0]), np.array([1.0, 0.0]))
        self.assertTrue(math.isfinite(cost))
        self.assertAlmostEqual(cost, 0.0)

    def test_sure_and_wrong_costs_minus_log_epsilon(self) -> None:
        # Without clipping: -log(0) is inf. With it, the wrong side is
        # clipped to EPSILON; on the 1 side, 1 - (1 - EPSILON) is not
        # exactly EPSILON in floating point, so compute it the same way.
        cases = (
            (0.0, 1.0, EPSILON),
            (1.0, 0.0, 1 - (1 - EPSILON)),
        )
        for probability, label, clipped_gap in cases:
            with self.subTest(probability=probability, label=label):
                cost = log_loss(np.array([probability]), np.array([label]))
                self.assertTrue(math.isfinite(cost))
                self.assertAlmostEqual(cost, -math.log(clipped_gap))

    def test_saturated_sigmoid_gives_a_finite_cost(self) -> None:
        # Past a score of about 37, sigmoid rounds to exactly 1 (and to
        # exactly 0 on the other side). errstate turns a log(0) into an
        # error instead of a warning.
        probabilities = sigmoid(np.array([40.0, -40.0]))
        with np.errstate(divide="raise", invalid="raise"):
            cost = log_loss(probabilities, np.array([1.0, 0.0]))
        self.assertTrue(math.isfinite(cost))

    def test_probabilities_are_not_modified(self) -> None:
        probabilities = np.array([0.0, 0.5, 1.0])
        log_loss(probabilities, np.array([0.0, 1.0, 1.0]))
        self.assertEqual(probabilities.tolist(), [0.0, 0.5, 1.0])


####################### TRAIN ONE HOUSE ########################

# Seven students: the house (y = 1) is exactly the ones with a positive
# score. Labels alternate in the rows, so that a shuffle mixing up rows
# and labels would wreck the learning.
SCORES = np.array([2.0, -1.5, 0.5, -2.0, 1.0, -0.5, 1.5])
SEPARABLE_INPUTS = np.column_stack([np.ones(len(SCORES)), SCORES])
SEPARABLE_TARGET = (SCORES > 0).astype(float)
EXPECTED_SIDES = (SCORES > 0).tolist()


def train_quietly(**options) -> np.ndarray:
    """
    Trains on the separable students without printing the cost.

    @param options  the batch size and the number of epochs
    @return         the weights learnt
    """
    return train_one_house(
        SEPARABLE_INPUTS, SEPARABLE_TARGET, show_cost=False, **options
    )


class TestTrainOneHouse(unittest.TestCase):
    """Checks the batch, stochastic and mini-batch gradient descents."""

    def test_one_weight_per_column(self) -> None:
        self.assertEqual(train_quietly(epochs=3).shape, (2,))

    def test_zero_epochs_keep_the_starting_weights(self) -> None:
        self.assertEqual(train_quietly(epochs=0).tolist(), [0.0, 0.0])

    def test_hand_computed_batch_step(self) -> None:
        # Weights at 0: h = 0.5 for both, errors h - y = -0.5 and 0.5.
        # Gradient: theta0 (-0.5 + 0.5) / 2 = 0, theta1 (2 * -0.5 - 2 *
        # 0.5) / 2 = -1, so one step gives 0 and alpha * 1.
        inputs = np.array([[1.0, 2.0], [1.0, -2.0]])
        weights = train_one_house(
            inputs, np.array([1.0, 0.0]), epochs=1, show_cost=False
        )
        self.assertAlmostEqual(weights[0], 0.0)
        self.assertAlmostEqual(weights[1], LEARNING_RATE)

    def test_batch_learns_the_house(self) -> None:
        weights = train_quietly(epochs=500)
        predicted = sigmoid(SEPARABLE_INPUTS @ weights) > 0.5
        self.assertEqual(predicted.tolist(), EXPECTED_SIDES)

    def test_stochastic_keeps_each_label_with_its_student(self) -> None:
        # One student per step, shuffled: still right only if every row
        # moves with its own label.
        weights = train_quietly(batch_size=1, epochs=100)
        predicted = sigmoid(SEPARABLE_INPUTS @ weights) > 0.5
        self.assertEqual(predicted.tolist(), EXPECTED_SIDES)

    def test_mini_batch_with_a_smaller_last_batch(self) -> None:
        # 7 students in batches of 3: the last one holds a single student.
        weights = train_quietly(batch_size=3, epochs=100)
        predicted = sigmoid(SEPARABLE_INPUTS @ weights) > 0.5
        self.assertEqual(predicted.tolist(), EXPECTED_SIDES)

    def test_last_batch_is_divided_by_its_own_size(self) -> None:
        # Three identical students, so the shuffle changes nothing. First
        # batch of 2: errors -0.5, gradient -0.5, weights 0.1 * 0.5 each.
        # Last batch of 1: error sigmoid(0.1) - 1, divided by 1, not 2.
        inputs = np.ones((3, 2))
        weights = train_one_house(
            inputs, np.ones(3), batch_size=2, epochs=1, show_cost=False
        )
        first_step = LEARNING_RATE * 0.5
        second_step = LEARNING_RATE * (1 - sigmoid(2 * first_step))
        self.assertAlmostEqual(weights[0], first_step + second_step)
        self.assertAlmostEqual(weights[1], first_step + second_step)

    def test_stochastic_shuffles_the_students(self) -> None:
        # The same steps, one student at a time in the order of the rows,
        # end elsewhere: the students were visited in another order.
        in_row_order = np.zeros(2)
        for row, label in zip(SEPARABLE_INPUTS, SEPARABLE_TARGET):
            error = sigmoid(row @ in_row_order) - label
            in_row_order = in_row_order - LEARNING_RATE * error * row
        shuffled = train_quietly(batch_size=1, epochs=1)
        self.assertNotEqual(shuffled.tolist(), in_row_order.tolist())

    def test_cost_goes_down_with_more_epochs(self) -> None:
        for batch_size in (None, 1, 3):
            with self.subTest(batch_size=batch_size):
                costs = [
                    log_loss(
                        sigmoid(
                            SEPARABLE_INPUTS
                            @ train_quietly(batch_size=batch_size, epochs=n)
                        ),
                        SEPARABLE_TARGET,
                    )
                    for n in (1, 10, 100)
                ]
                self.assertGreater(costs[0], costs[1])
                self.assertGreater(costs[1], costs[2])

    def test_whole_set_batch_is_the_batch_descent(self) -> None:
        # None, the number of students or more: one step per epoch.
        expected = train_quietly(epochs=20)
        for batch_size in (len(SCORES), len(SCORES) + 5):
            with self.subTest(batch_size=batch_size):
                weights = train_quietly(batch_size=batch_size, epochs=20)
                self.assertEqual(weights.tolist(), expected.tolist())

    def test_default_epochs_depend_on_the_batch_size(self) -> None:
        # One batch of everyone: ITERATIONS steps. Smaller batches take
        # many steps per epoch: BATCHED_EPOCHS is enough.
        cases = [
            (None, ITERATIONS),
            (len(SCORES), ITERATIONS),
            (1, BATCHED_EPOCHS),
            (3, BATCHED_EPOCHS),
        ]
        for batch_size, epochs in cases:
            with self.subTest(batch_size=batch_size):
                self.assertEqual(
                    train_quietly(batch_size=batch_size).tolist(),
                    train_quietly(
                        batch_size=batch_size, epochs=epochs
                    ).tolist(),
                )

    def test_given_epochs_override_the_default(self) -> None:
        self.assertNotEqual(
            train_quietly(batch_size=1).tolist(),
            train_quietly(batch_size=1, epochs=BATCHED_EPOCHS + 5).tolist(),
        )

    def test_stochastic_differs_from_batch(self) -> None:
        batch = train_quietly(epochs=5)
        stochastic = train_quietly(batch_size=1, epochs=5)
        self.assertNotEqual(batch.tolist(), stochastic.tolist())

    def test_same_seed_gives_the_same_model(self) -> None:
        first = train_quietly(batch_size=1, epochs=10)
        second = train_quietly(batch_size=1, epochs=10)
        self.assertEqual(first.tolist(), second.tolist())

    def test_inputs_are_not_modified(self) -> None:
        inputs = SEPARABLE_INPUTS.copy()
        target = SEPARABLE_TARGET.copy()
        train_one_house(
            inputs, target, batch_size=1, epochs=3, show_cost=False
        )
        self.assertEqual(inputs.tolist(), SEPARABLE_INPUTS.tolist())
        self.assertEqual(target.tolist(), SEPARABLE_TARGET.tolist())

    def test_shows_the_cost_a_fixed_number_of_times(self) -> None:
        for epochs in (30, 1000):
            with self.subTest(epochs=epochs):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    train_one_house(
                        SEPARABLE_INPUTS, SEPARABLE_TARGET, epochs=epochs
                    )
                self.assertEqual(
                    output.getvalue().count("cost"), COST_REPORTS
                )

    def test_quiet_training_prints_nothing(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            train_quietly(batch_size=1, epochs=3)
        self.assertEqual(output.getvalue(), "")


######################### TRAIN MODEL ##########################

# Four students per house, on one course that sets the houses apart.
CLASSROOM = pd.DataFrame(
    {
        HOUSE_COLUMN: ["Gryffindor", "Slytherin"] * 4,
        "Flying": [9.0, -8.0, 7.5, -9.5, 8.0, -7.0, 10.0, -8.5],
    }
)


class TestTrainModel(unittest.TestCase):
    """Checks the one-vs-all training and the options it passes on."""

    def test_one_list_of_weights_per_house(self) -> None:
        model = train_model(CLASSROOM, ["Flying"], epochs=5, show_cost=False)
        self.assertEqual(list(model["weights"]), ["Gryffindor", "Slytherin"])
        for weights in model["weights"].values():
            self.assertIsInstance(weights, list)
            self.assertEqual(len(weights), 2)

    def test_scaling_comes_from_the_dataset(self) -> None:
        model = train_model(CLASSROOM, ["Flying"], epochs=1, show_cost=False)
        scaling = model["scaling"]["Flying"]
        # 9 - 8 + 7.5 - 9.5 + 8 - 7 + 10 - 8.5 = 1.5, over 8 students.
        self.assertAlmostEqual(scaling["mean"], 0.1875)
        self.assertGreater(scaling["std"], 0)

    def test_passes_the_batch_size_and_epochs_on(self) -> None:
        batch = train_model(CLASSROOM, ["Flying"], epochs=5, show_cost=False)
        stochastic = train_model(
            CLASSROOM, ["Flying"], batch_size=1, epochs=5, show_cost=False
        )
        longer = train_model(CLASSROOM, ["Flying"], epochs=6, show_cost=False)
        self.assertNotEqual(batch["weights"], stochastic["weights"])
        self.assertNotEqual(batch["weights"], longer["weights"])

    def test_learns_to_sort_the_classroom(self) -> None:
        for batch_size in (None, 1, 3):
            with self.subTest(batch_size=batch_size):
                model = train_model(
                    CLASSROOM, ["Flying"], batch_size=batch_size,
                    show_cost=False,
                )
                self.assertEqual(
                    predict_houses(CLASSROOM, model),
                    CLASSROOM[HOUSE_COLUMN].tolist(),
                )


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
