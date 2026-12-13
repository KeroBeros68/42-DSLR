"""
Displays the scores of two courses against each other, to find the two
courses whose features are similar.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import argparse
import itertools
import sys

from matplotlib import pyplot as plt

from toolkit.loader import load, numeric_columns
from toolkit.stats import pearson_correlation


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

DEFAULT_DATASET = "datasets/dataset_train.csv"
HOUSE_COLUMN = "Hogwarts House"


###############################################################################
#                                    MAIN                                     #
###############################################################################


def main() -> None:
    """Loads the dataset given as argument and plots two of its courses."""
    parser = argparse.ArgumentParser(
        description="Display a scatter plot of the two similar courses."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=DEFAULT_DATASET,
        help=f"path of the CSV dataset (default: {DEFAULT_DATASET})",
    )
    args = parser.parse_args()

    try:
        dataset = load(args.file)
    except (OSError, ValueError) as error:
        sys.exit(f"scatter_plot.py: error: {error}")

    columns = numeric_columns(dataset)

    # The sign does not matter: -1 links two courses as tightly as 1.
    course_pairs = itertools.combinations(columns, 2)
    best_strength = 0.0
    best_match = None
    for x_course, y_course in course_pairs:
        # One point per student: drop those missing either of the two
        # scores, so that both values of a pair belong to the same student.
        graded_students = dataset.dropna(
            how="any", subset=[x_course, y_course]
        )
        correlation = pearson_correlation(
            graded_students[x_course], graded_students[y_course]
        )
        # NaN never compares greater, so undefined correlations are skipped.
        if abs(correlation) > best_strength:
            best_strength = abs(correlation)
            best_match = (x_course, y_course, correlation)

    if best_match is None:
        sys.exit("scatter_plot.py: error: no pair of correlated courses")

    x_course, y_course, correlation = best_match
    print(f"Most similar courses: {x_course} and {y_course} "
          f"(correlation {correlation:.4f})")

    graded_students = dataset.dropna(how="any", subset=[x_course, y_course])

    if HOUSE_COLUMN not in dataset.columns:
        sys.exit(f"scatter_plot.py: error: no {HOUSE_COLUMN} column")

    # Sorted, so that each house keeps the same color as in the histograms.
    houses = sorted(set(graded_students[HOUSE_COLUMN].dropna()))
    if not houses:
        sys.exit(f"scatter_plot.py: error: the {HOUSE_COLUMN} column is empty")

    figure, axes = plt.subplots(figsize=(9, 7))
    for house in houses:
        students = graded_students[graded_students[HOUSE_COLUMN] == house]
        axes.scatter(
            students[x_course],
            students[y_course],
            label=house,
            alpha=0.5,
            s=12,
        )
    axes.set_title(f"{y_course} vs {x_course}")
    axes.set_xlabel(x_course)
    axes.set_ylabel(y_course)
    axes.legend(title=HOUSE_COLUMN)

    figure.savefig("scatter.png")


if __name__ == "__main__":
    main()
