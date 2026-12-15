"""
Estimates the accuracy of the model on students it has never seen: trains
on part of the training dataset, predicts the rest, and compares with the
true houses. Repeated with several shuffles, to see the spread.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import pandas as pd

from toolkit.cli import TRAINING_DATASET, exit_with_error, load_dataset
from toolkit.loader import HOUSE_COLUMN
from toolkit.logistic import FEATURES, predict_houses, train_model
from toolkit.stats import count, mean, minimum


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

# The share of the students kept aside to measure the accuracy; the model
# trains on the others.
VALIDATION_SHARE = 0.2

# One shuffle per seed: fixed seeds give the same splits at every run.
SEEDS = range(10)

# The accuracy asked by the subject, on the hidden test truth.
ACCURACY_TARGET = 0.98


###############################################################################
#                                   HELPERS                                   #
###############################################################################

def split_dataset(
    dataset: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Shuffles the students with a fixed seed, then cuts them in two: the
    training part and the VALIDATION_SHARE kept aside.

    @param dataset  the students, with their house
    @param seed     the seed of the shuffle
    @return         the training part, then the validation part
    """
    # The index is kept: it still names each student after the shuffle.
    shuffled = dataset.sample(frac=1, random_state=seed)

    validation_count = int(len(shuffled) * VALIDATION_SHARE)
    training_count = len(shuffled) - validation_count
    training_part = shuffled.iloc[:training_count]
    validation_part = shuffled.iloc[training_count:]
    return training_part, validation_part


def accuracy(predicted: list[str], actual: pd.Series) -> float:
    """
    Gives the share of students whose predicted house is the true one.
    Raises ValueError if there is no student, or if the two lists do not
    have the same length.

    @param predicted  the predicted house of each student
    @param actual     the true house of each student, in the same order
    @return           the accuracy, between 0 and 1
    """
    if len(actual) == 0:
        raise ValueError("no student to measure the accuracy on")

    # zip walks the Series by position, not by index; strict stops it from
    # silently dropping the end of the longer list. True counts as 1.
    matches = sum(
        predicted_house == true_house
        for predicted_house, true_house in zip(predicted, actual, strict=True)
    )
    return matches / len(actual)


def find_mistakes(
    validation_part: pd.DataFrame, predicted_houses: list[str]
) -> pd.DataFrame:
    """
    Keeps the students whose predicted house is wrong, with what may
    explain it: the courses of the model where their score is missing.

    @param validation_part   the students that were predicted
    @param predicted_houses  their predicted house, in the same order
    @return                  one row per mistake, under the student's
                             index: "true", "predicted" and "missing"
                             (the missing courses, comma separated)
    """
    missing_scores = validation_part[FEATURES].isna()
    students = pd.DataFrame(
        {
            "true": validation_part[HOUSE_COLUMN],
            # A list has no index: it is laid out by position.
            "predicted": predicted_houses,
            "missing": [
                ", ".join(missing_scores.columns[row])
                for row in missing_scores.to_numpy()
            ],
        },
        index=validation_part.index,
    )
    return students[students["true"] != students["predicted"]]


def show_mistakes(dataset: pd.DataFrame, mistakes: pd.DataFrame) -> None:
    """
    Shows every student wrongly predicted at least once, with the number
    of splits that got them wrong, and compares how often a score is
    missing among the mistakes and among all the students.

    @param dataset   all the students, to compare with
    @param mistakes  the mistakes of every split, put together
    """
    if mistakes.empty:
        print("no mistake")
        return

    # A student can be in the validation part of several splits: one row
    # per student, counting the splits with the toolkit, not pandas.
    rows = {}
    for index, student_mistakes in mistakes.groupby(level=0):
        first_mistake = student_mistakes.iloc[0]
        rows[index] = {
            "true": first_mistake["true"],
            "predicted": first_mistake["predicted"],
            "splits": count(student_mistakes.index),
            "missing": first_mistake["missing"],
        }
    by_student = pd.DataFrame.from_dict(rows, orient="index")
    by_student.index.name = mistakes.index.name
    by_student = by_student.sort_values("splits", ascending=False)
    print(f"\n{len(by_student)} students wrongly predicted:")
    print(by_student.to_string())

    # 1 for a student with a gap, 0 otherwise: the mean is the share.
    with_gap_overall = dataset[FEATURES].isna().any(axis=1)
    with_gap_mistakes = by_student["missing"] != ""
    share_overall = mean(with_gap_overall.to_numpy(dtype=float))
    share_mistakes = mean(with_gap_mistakes.to_numpy(dtype=float))
    print(
        f"\nstudents with a missing score: "
        f"{share_overall:.1%} of all, "
        f"{share_mistakes:.1%} of the wrongly predicted"
    )


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the training dataset given as argument and validates on it."""
    dataset = load_dataset(
        "Estimate the accuracy of the model on unseen students.",
        TRAINING_DATASET,
    )

    accuracies = []
    mistakes = []
    for seed in SEEDS:
        training_part, validation_part = split_dataset(dataset, seed)
        try:
            model = train_model(training_part, FEATURES, show_cost=False)
            predicted_houses = predict_houses(validation_part, model)
            seed_accuracy = accuracy(
                predicted_houses, validation_part[HOUSE_COLUMN]
            )
        except ValueError as error:
            exit_with_error(str(error))
        except KeyError as error:
            exit_with_error(f"missing in the dataset: {error.args[0]}")

        accuracies.append(seed_accuracy)
        mistakes.append(find_mistakes(validation_part, predicted_houses))
        print(f"seed {seed}: accuracy {seed_accuracy:.2%}")

    # The worst split matters as much as the mean: the hidden test set is
    # one more split, and it may be an unlucky one.
    print(f"mean:  {mean(accuracies):.2%}")
    print(f"worst: {minimum(accuracies):.2%}")
    print(f"target: {ACCURACY_TARGET:.0%}")
    if minimum(accuracies) < ACCURACY_TARGET:
        print("some splits fall below the target")
    else:
        print("every split reaches the target")

    show_mistakes(dataset, pd.concat(mistakes))


if __name__ == "__main__":
    main()
