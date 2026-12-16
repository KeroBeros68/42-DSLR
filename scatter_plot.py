"""
Displays the scores of two courses against each other, to find the two
courses whose features are similar.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import itertools

from matplotlib import pyplot as plt

from toolkit.cli import (
    TRAINING_DATASET,
    create_parser,
    exit_with_error,
    load_or_exit,
)
from toolkit.loader import (
    HOUSE_COLUMN,
    numeric_columns,
    split_by_house,
)
from toolkit.plots import draw_house_scatter
from toolkit.stats import pearson_correlation


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the dataset given as argument and plots two of its courses."""
    parser = create_parser(
        "Display a scatter plot of the two similar courses.",
        TRAINING_DATASET,
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="save the figure to scatter.png instead of displaying it",
    )
    args = parser.parse_args()
    dataset = load_or_exit(args.file)

    columns = numeric_columns(dataset)
    if not columns:
        exit_with_error("no numeric column in the dataset")

    try:
        students_per_house = split_by_house(dataset)
    except ValueError as error:
        exit_with_error(str(error))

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
        exit_with_error("no pair of correlated courses")

    x_course, y_course, correlation = best_match
    print(
        f"Most similar courses: {x_course} and {y_course} "
        f"(correlation {correlation:.4f})"
    )

    figure, axes = plt.subplots(figsize=(9, 7))
    draw_house_scatter(axes, students_per_house, x_course, y_course)
    axes.set_title(f"{y_course} vs {x_course}")
    axes.set_xlabel(x_course)
    axes.set_ylabel(y_course)
    axes.legend(title=HOUSE_COLUMN)

    if args.save:
        figure.savefig("scatter.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
