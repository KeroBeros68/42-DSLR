"""Displays statistics for every numeric feature of a CSV dataset."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from functools import partial
import shutil

import numpy as np
import pandas as pd

from toolkit.cli import exit_with_error, load_dataset
from toolkit.loader import column_values, numeric_columns
from toolkit.stats import count, maximum, mean, minimum, percentile, std


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

# The statistics of the table, by label, in display order.
STATISTICS = {
    "Count": count,
    "Mean": mean,
    "Std": std,
    "Min": minimum,
    "25%": partial(percentile, percent=25),
    "50%": partial(percentile, percent=50),
    "75%": partial(percentile, percent=75),
    "Max": maximum,
}


###############################################################################
#                                   HELPERS                                   #
###############################################################################

def describe_column(values: np.ndarray) -> dict[str, float]:
    """
    Computes every statistic of the table for one column.

    @param values  the values of the column, with no NaN
    @return        each statistic, by label, in display order
    """
    return {label: compute(values) for label, compute in STATISTICS.items()}


###############################################################################
#                                    MAIN                                     #
###############################################################################

def main() -> None:
    """Displays the statistics of the dataset given as argument."""
    dataset = load_dataset(
        "Display statistics for all numeric features of a dataset."
    )

    columns = numeric_columns(dataset)
    if not columns:
        exit_with_error("no numeric column in the dataset")

    statistics = {
        column: describe_column(column_values(dataset, column))
        for column in columns
    }
    width = shutil.get_terminal_size().columns
    with pd.option_context(
        "display.max_columns", None, "display.width", width
    ):
        print(pd.DataFrame(statistics))


if __name__ == "__main__":
    main()
