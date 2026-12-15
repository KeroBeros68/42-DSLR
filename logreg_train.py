"""
Trains a one-vs-all logistic regression by gradient descent, to predict the
Hogwarts house of a student from their scores, and saves the weights for
logreg_predict.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import json

from toolkit.cli import TRAINING_DATASET, exit_with_error, load_dataset
from toolkit.logistic import FEATURES, MODEL_FILE, train_model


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
        model = train_model(dataset, FEATURES)
    except ValueError as error:
        exit_with_error(str(error))
    except KeyError as error:
        exit_with_error(f"missing in the dataset: {error.args[0]}")

    # Everything logreg_predict needs, so that it recomputes nothing.
    try:
        with open(MODEL_FILE, "w", encoding="utf-8") as model_file:
            json.dump(model, model_file, indent=4)
    except OSError as error:
        exit_with_error(f"cannot write {MODEL_FILE}: {error.strerror}")
    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
