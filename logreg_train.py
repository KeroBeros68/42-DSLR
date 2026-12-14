"""
Trains a one-vs-all logistic regression by gradient descent, to predict the
Hogwarts house of a student from their scores, and saves the weights for
logreg_predict.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import json

import numpy as np

from toolkit.cli import TRAINING_DATASET, exit_with_error, load_dataset
from toolkit.loader import HOUSE_COLUMN, column_values, split_by_house
from toolkit.logistic import MODEL_FILE, sigmoid
from toolkit.preprocessing import standardize
from toolkit.stats import mean, std


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

# The courses the model learns from, in the order of their weights. Left
# out: Arithmancy and Care of Magical Creatures (same scores in every
# house), and Astronomy (a copy of Defense Against the Dark Arts, with
# more missing scores).
FEATURES = [
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
]

# The gradient descent: the size of each step (alpha in the formulas), the
# number of steps, and how often the cost is shown while training.
LEARNING_RATE = 0.1
ITERATIONS = 1000
COST_REPORT_INTERVAL = 100


###############################################################################
#                                   HELPERS                                   #
###############################################################################

def log_loss(probabilities: np.ndarray, target: np.ndarray) -> float:
    """
    Measures how wrong the probabilities are, on average: close to 0 when
    they are right and confident, large when they are confidently wrong.

    @param probabilities  the predicted probability of each student, h
    @param target         1 for the students of the house, 0 for the others
    @return               the mean log-loss
    """
    # - [ y * log(h) + (1 - y) * log(1 - h) ]: since y is 1 or 0, the first
    # sum only counts the students of the house, the second only the others.
    house_loss = target @ np.log(probabilities)
    others_loss = (1 - target) @ np.log(1 - probabilities)
    return -(house_loss + others_loss) / len(target)


def train_one_house(inputs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Learns, by gradient descent, the weights of the model that tells the
    students of one house from all the others. Shows the cost every
    COST_REPORT_INTERVAL iterations: it must go down.

    @param inputs  X: one row per student, a first column of 1, then the
                   standardized features
    @param target  y: 1 for the students of the house, 0 for the others
    @return        the weights, theta0 first, one per column of X
    """
    student_count, column_count = inputs.shape

    # All at 0: the model starts at a probability of 0.5 for every student.
    weights = np.zeros(column_count)
    for iteration in range(ITERATIONS):
        probabilities = sigmoid(inputs @ weights)
        errors = probabilities - target
        gradient = inputs.T @ errors / student_count
        weights = weights - LEARNING_RATE * gradient

        if iteration % COST_REPORT_INTERVAL == 0:
            cost = log_loss(probabilities, target)
            print(f"  iteration {iteration:4d}: cost {cost:.4f}")

    return weights


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the training dataset given as argument and trains the model."""
    dataset = load_dataset(
        "Train a one-vs-all logistic regression on a dataset.",
        TRAINING_DATASET,
    )

    try:
        houses = list(split_by_house(dataset))
    except ValueError as error:
        exit_with_error(str(error))

    targets = {
        house: (dataset[HOUSE_COLUMN] == house).astype(float)
        for house in houses
    }

    dataset = dataset[[HOUSE_COLUMN, *FEATURES]]
    scaling = {}
    for feature in FEATURES:
        course_scores = column_values(dataset, feature)
        scaling[feature] = {
            "mean": mean(course_scores),
            "std": std(course_scores),
        }

    for feature, statistics in scaling.items():
        dataset[feature] = standardize(
            dataset[feature], statistics["mean"], statistics["std"]
        )

    # X in the formulas: one row per student, a first column of 1 for the
    # fictitious score x0 that carries theta0, then one per feature.
    inputs = np.concatenate(
        (
            np.ones([len(dataset), 1]),
            dataset[FEATURES].to_numpy(dtype=float),
        ),
        axis=1,
    )

    # One-vs-all: one model per house, each trained on its own.
    weights = {}
    for house in houses:
        print(house)
        house_weights = train_one_house(inputs, targets[house].to_numpy())
        # JSON knows lists, not numpy arrays.
        weights[house] = house_weights.tolist()

    # Everything logreg_predict needs, so that it recomputes nothing.
    model = {"features": FEATURES, "scaling": scaling, "weights": weights}
    try:
        with open(MODEL_FILE, "w", encoding="utf-8") as model_file:
            json.dump(model, model_file, indent=4)
    except OSError as error:
        exit_with_error(f"cannot write {MODEL_FILE}: {error.strerror}")
    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
