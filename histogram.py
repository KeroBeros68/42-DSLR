"""
Displays, for every course, the score distribution of each Hogwarts house,
to find the course whose scores are homogeneous between the four houses.
"""

###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import argparse
import sys

from matplotlib import pyplot as plt

from toolkit.loader import column_values, load, numeric_columns

###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

DEFAULT_DATASET = "datasets/dataset_train.csv"
HOUSE_COLUMN = "Hogwarts House"


###############################################################################
#                                    MAIN                                     #
###############################################################################


def main() -> None:
    """Loads the dataset given as argument and plots its histograms."""
    parser = argparse.ArgumentParser(
        description="Display the score distribution of each house, "
        "for every course."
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
        sys.exit(f"histogram.py: error: {error}")

    if HOUSE_COLUMN not in dataset.columns:
        sys.exit(f"histogram.py: error: no {HOUSE_COLUMN} column")

    # Sorted, so that each house keeps the same color on every plot.
    houses = sorted(set(dataset[HOUSE_COLUMN].dropna()))
    if not houses:
        sys.exit(f"histogram.py: error: the {HOUSE_COLUMN} column is empty")

    columns = numeric_columns(dataset)

    students_per_house = {
        house: dataset[dataset[HOUSE_COLUMN] == house] for house in houses
    }

    figure, axes = plt.subplots(nrows=4, ncols=4, figsize=(16, 12))
    grid = axes.flat

    for course_axes, course in zip(grid, columns):
        scores_per_house = {
            house: column_values(students, course)
            for house, students in students_per_house.items()
        }
        course_axes.hist(
            list(scores_per_house.values()),
            label=houses,
            alpha=0.4,
            density=True,
            histtype="stepfilled",
        )
        course_axes.set_title(course)

    for unused_axes in grid[len(columns):]:
        unused_axes.axis("off")
    handles, labels = grid[0].get_legend_handles_labels()
    grid[-1].legend(handles, labels, loc="center", title=HOUSE_COLUMN)

    figure.supxlabel("Score")
    figure.supylabel("Density")
    figure.tight_layout()
    figure.savefig("histogram.png")


if __name__ == "__main__":
    main()
