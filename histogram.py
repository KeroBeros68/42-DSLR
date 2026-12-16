"""
Displays, for every course, the score distribution of each Hogwarts house,
to find the course whose scores are homogeneous between the four houses.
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
from toolkit.loader import (
    HOUSE_COLUMN,
    numeric_columns,
    split_by_house,
)
from toolkit.plots import draw_house_histogram


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Loads the dataset given as argument and plots its histograms."""
    parser = create_parser(
        "Display the score distribution of each house, for every course.",
        TRAINING_DATASET,
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="save the figure to histogram.png instead of displaying it",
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

    figure, axes = plt.subplots(nrows=4, ncols=4, figsize=(16, 12))
    grid = axes.flat

    for course_axes, course in zip(grid, columns):
        draw_house_histogram(course_axes, students_per_house, course)
        course_axes.set_title(course)

    for unused_axes in grid[len(columns):]:
        unused_axes.axis("off")
    handles, labels = grid[0].get_legend_handles_labels()
    grid[-1].legend(handles, labels, loc="center", title=HOUSE_COLUMN)

    figure.supxlabel("Score")
    figure.supylabel("Density")
    figure.tight_layout()
    if args.save:
        figure.savefig("histogram.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
