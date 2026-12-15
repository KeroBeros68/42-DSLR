"""
The one-vs-all logistic regression, shared by logreg_train, logreg_predict
and validate: the courses it learns from, the gradient descent that learns
the weights, and the prediction of a house from the weights.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import numpy as np
import pandas as pd

from toolkit.loader import HOUSE_COLUMN, column_values, split_by_house
from toolkit.preprocessing import build_inputs
from toolkit.stats import mean, std


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

# Written by logreg_train, read by logreg_predict: the features, their
# scaling and the weights of every house.
MODEL_FILE = "model.json"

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
#                                 PUBLIC API                                  #
###############################################################################

######################## PROBABILITIES #########################

def sigmoid(scores: np.ndarray) -> np.ndarray:
    """
    Squeezes each score into a probability between 0 and 1: 0 gives 0.5,
    large scores get close to 1, very negative ones close to 0. Works on
    a single number as well as on an array, element by element.

    @param scores  the weighted scores, z in the formulas
    @return        the probabilities, h in the formulas
    """
    return 1 / (1 + np.exp(-scores))


########################### TRAINING ###########################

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


def train_one_house(
    inputs: np.ndarray, target: np.ndarray, show_cost: bool = True
) -> np.ndarray:
    """
    Learns, by gradient descent, the weights of the model that tells the
    students of one house from all the others. Shows the cost every
    COST_REPORT_INTERVAL iterations, if asked: it must go down.

    @param inputs     X: one row per student, a first column of 1, then
                      the standardized features
    @param target     y: 1 for the students of the house, 0 for the others
    @param show_cost  whether to print the cost while training
    @return           the weights, theta0 first, one per column of X
    """
    student_count, column_count = inputs.shape

    # All at 0: the model starts at a probability of 0.5 for every student.
    weights = np.zeros(column_count)
    for iteration in range(ITERATIONS):
        probabilities = sigmoid(inputs @ weights)
        errors = probabilities - target
        gradient = inputs.T @ errors / student_count
        weights = weights - LEARNING_RATE * gradient

        if show_cost and iteration % COST_REPORT_INTERVAL == 0:
            cost = log_loss(probabilities, target)
            print(f"  iteration {iteration:4d}: cost {cost:.4f}")

    return weights


def train_model(
    dataset: pd.DataFrame, features: list[str], show_cost: bool = True
) -> dict:
    """
    Trains one model per house on the students of a dataset, one-vs-all.
    The scaling comes from this dataset only: it is the training set.
    Raises ValueError if the house column is missing or empty, and
    KeyError if a feature is not a column of the dataset.

    @param dataset    the training students, with their house
    @param features   the courses to learn from, in order
    @param show_cost  whether to print each house and its cost
    @return           the model: "features", "scaling" (the mean and std
                      of each feature) and "weights" (a list per house),
                      ready to be saved as JSON
    """
    houses = list(split_by_house(dataset))

    scaling = {}
    for feature in features:
        course_scores = column_values(dataset, feature)
        scaling[feature] = {
            "mean": mean(course_scores),
            "std": std(course_scores),
        }
    inputs = build_inputs(dataset, features, scaling)

    weights = {}
    for house in houses:
        if show_cost:
            print(house)
        target = (dataset[HOUSE_COLUMN] == house).to_numpy(dtype=float)
        # JSON knows lists, not numpy arrays.
        weights[house] = train_one_house(inputs, target, show_cost).tolist()

    return {"features": list(features), "scaling": scaling, "weights": weights}


########################## PREDICTION ##########################

def predict_probabilities(dataset: pd.DataFrame, model: dict) -> pd.DataFrame:
    """
    Gives each student of a dataset the probability, by the model of each
    house, of belonging to that house. The dataset is prepared with the
    scaling of the model, that is with the training statistics. Raises
    KeyError if a feature of the model is not a column of the dataset.

    @param dataset  the students to sort, with the features of the model
    @param model    a model as returned by train_model
    @return         one row per student, under the dataset's index, and
                    one column per house
    """
    inputs = build_inputs(dataset, model["features"], model["scaling"])

    # One-vs-all: each house's model scores every student on its own, so
    # a row does not have to add up to 1.
    houses = list(model["weights"])
    probabilities_by_house = np.stack(
        [sigmoid(inputs @ np.array(model["weights"][house]))
         for house in houses]
    )
    # The stack has one row per house: transposed, one row per student.
    return pd.DataFrame(
        probabilities_by_house.T, index=dataset.index, columns=houses
    )


def predict_houses(dataset: pd.DataFrame, model: dict) -> list[str]:
    """
    Gives each student of a dataset the house whose model is the most
    confident about them. Raises KeyError if a feature of the model is
    not a column of the dataset.

    @param dataset  the students to sort, with the features of the model
    @param model    a model as returned by train_model
    @return         the predicted house of each student, in dataset order
    """
    probabilities = predict_probabilities(dataset, model)
    # For each row, the name of the column holding the highest value.
    return probabilities.idxmax(axis=1).tolist()
