"""
Trains a one-vs-all logistic regression by gradient descent, to predict the
Hogwarts house of a student from their scores, and saves the weights for
logreg_predict.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import json

from toolkit.cli import (
    TRAINING_DATASET,
    create_parser,
    exit_with_error,
    load_or_exit,
    positive_integer,
)
from toolkit.logistic import (
    BATCHED_EPOCHS,
    FEATURES,
    ITERATIONS,
    MODEL_FILE,
    train_model,
)


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the training dataset given as argument and trains the model."""
    parser = create_parser(
        "Train a one-vs-all logistic regression on a dataset.",
        TRAINING_DATASET,
    )
    # Without options: the batch gradient descent of the mandatory part.
    parser.add_argument(
        "--batch-size",
        type=positive_integer,
        help="students per step: 1 for the stochastic gradient descent, "
        "a few dozen for the mini-batch one (default: all of them)",
    )
    parser.add_argument(
        "--epochs",
        type=positive_integer,
        help=f"passes over the students (default: {ITERATIONS} with all "
        f"the students in one batch, {BATCHED_EPOCHS} with smaller batches)",
    )
    args = parser.parse_args()
    dataset = load_or_exit(args.file)

    try:
        model = train_model(
            dataset, FEATURES, batch_size=args.batch_size, epochs=args.epochs
        )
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
