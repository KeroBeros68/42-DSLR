"""
Predicts the Hogwarts house of every student of a dataset with the model
saved by logreg_train, and writes the answers to houses.csv.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import json

import pandas as pd

from toolkit.cli import create_parser, exit_with_error, load_or_exit
from toolkit.loader import HOUSE_COLUMN
from toolkit.logistic import MODEL_FILE, predict_houses


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

TEST_DATASET = "datasets/dataset_test.csv"

# The answer expected by the subject: "Index,Hogwarts House", one row per
# student.
PREDICTIONS_FILE = "houses.csv"


###############################################################################
#                                   HELPERS                                   #
###############################################################################

def read_model(path: str) -> dict:
    """
    Reads the model saved by logreg_train, and checks that it holds what
    the prediction needs: the features, the scaling of each of them, and
    for each house one weight per feature plus theta0. Stops the program
    with a message if the file cannot be read or is not such a model.

    @param path  the path of the model file
    @return      the model: "features", "scaling" and "weights"
    """
    try:
        with open(path, encoding="utf-8") as model_file:
            model = json.load(model_file)
    except OSError as error:
        exit_with_error(f"cannot read {path}: {error.strerror}")
    except ValueError:
        # Not JSON at all (JSONDecodeError), or not even text.
        exit_with_error(f"{path} is not a JSON file")

    try:
        features = model["features"]
        weights = model["weights"]
        for feature in features:
            model["scaling"][feature]["mean"]
            model["scaling"][feature]["std"]
        for house_weights in weights.values():
            if len(house_weights) != len(features) + 1:
                raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError):
        exit_with_error(f"{path} is not a model saved by logreg_train")
    if not weights:
        exit_with_error(f"{path} holds no house")

    return model


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the dataset given as argument and predicts its houses."""
    parser = create_parser(
        "Predict the Hogwarts house of every student of a dataset.",
        TEST_DATASET,
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=MODEL_FILE,
        help=f"path of the model saved by logreg_train "
        f"(default: {MODEL_FILE})",
    )
    args = parser.parse_args()
    dataset = load_or_exit(args.file)

    model = read_model(args.model)

    missing = [
        feature for feature in model["features"] if feature not in dataset
    ]
    if missing:
        exit_with_error(f"missing in the dataset: {', '.join(missing)}")

    # Prepared exactly as for training, with the training statistics.
    predicted_houses = predict_houses(dataset, model)

    # The dataset's own index, so that each answer goes to its student.
    predictions = pd.DataFrame(
        {HOUSE_COLUMN: predicted_houses}, index=dataset.index
    )
    try:
        predictions.to_csv(PREDICTIONS_FILE, index_label="Index")
    except OSError as error:
        exit_with_error(f"cannot write {PREDICTIONS_FILE}: {error.strerror}")
    print(f"Predictions saved to {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
