"""
Draws the students of each Hogwarts house into an axes given by the caller,
which keeps the figure, the titles, the legend and the saving to itself.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from matplotlib.axes import Axes
import pandas as pd

from toolkit.loader import column_values


###############################################################################
#                                 PUBLIC API                                  #
###############################################################################

def draw_house_scatter(
    axes: Axes,
    students_per_house: dict[str, pd.DataFrame],
    x_course: str,
    y_course: str,
) -> None:
    """
    Draws one point per student, one color per house, with the scores of
    one course against another. Students missing either score are left
    out, so that both coordinates of a point belong to the same student.

    @param axes                where to draw
    @param students_per_house  the students of each house, by house name
    @param x_course            the course on the horizontal axis
    @param y_course            the course on the vertical axis
    """
    for house, students in students_per_house.items():
        graded_students = students.dropna(subset=[x_course, y_course])
        axes.scatter(
            graded_students[x_course],
            graded_students[y_course],
            label=house,
            alpha=0.5,
            s=12,
        )


def draw_house_histogram(
    axes: Axes, students_per_house: dict[str, pd.DataFrame], course: str
) -> None:
    """
    Draws the score distribution of one course, one color per house.
    Each house is normalized to an area of 1, so that houses of different
    sizes can be compared; all of them share the same bins. Students
    missing the score are left out.

    @param axes                where to draw
    @param students_per_house  the students of each house, by house name
    @param course              the course whose scores are drawn
    """
    scores_per_house = {
        house: column_values(students, course)
        for house, students in students_per_house.items()
    }
    axes.hist(
        list(scores_per_house.values()),
        label=list(students_per_house),
        alpha=0.4,
        density=True,
        histtype="stepfilled",
    )
