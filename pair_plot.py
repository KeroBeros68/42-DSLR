"""
Displays every pair of courses against each other in one grid, with each
course's histogram on the diagonal, to choose the features to keep for
the logistic regression.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from matplotlib import pyplot as plt

from toolkit.cli import (
    TRAINING_DATASET,
    create_parser,
    exit_with_error,
    load_or_exit,
)
from toolkit.loader import HOUSE_COLUMN, numeric_columns, split_by_house
from toolkit.plots import draw_house_histogram, draw_house_scatter


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the dataset given as argument and plots its pair plot."""
    parser = create_parser(
        "Display a scatter plot matrix of every course.",
        TRAINING_DATASET,
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="save the figure to pair_plot.png instead of displaying it",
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

    # squeeze=False keeps a 2D grid of axes, even with a single course.
    figure, axes = plt.subplots(
        nrows=len(columns), ncols=len(columns), figsize=(28, 24),
        squeeze=False,
    )
    last_row = len(columns) - 1

    for row, y_course in enumerate(columns):
        for column, x_course in enumerate(columns):
            cell = axes[row, column]
            if row == column:
                draw_house_histogram(cell, students_per_house, x_course)
            else:
                draw_house_scatter(
                    cell, students_per_house, x_course, y_course
                )

            cell.set_xticks([])
            cell.set_yticks([])
            if column == 0:
                cell.set_ylabel(y_course, fontsize=10)
            if row == last_row:
                cell.set_xlabel(x_course, fontsize=10)

    handles, labels = axes[last_row, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, title=HOUSE_COLUMN, loc="upper center",
        ncols=len(labels), fontsize=14, title_fontsize=14, markerscale=3,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    if args.save:
        figure.savefig("pair_plot.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
