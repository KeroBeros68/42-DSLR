"""Displays statistics for every numeric feature of a CSV dataset."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from functools import partial
import shutil

import pandas as pd

from toolkit.cli import exit_with_error, load_dataset
from toolkit.loader import column_values, numeric_columns
from toolkit.stats import (
    count,
    interquartile_range,
    kurtosis,
    maximum,
    mean,
    minimum,
    percentile,
    skewness,
    std,
    value_range,
    variance,
)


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
    "Range": value_range,
    "IQR": interquartile_range,
    "Variance": variance,
    "Skewness": skewness,
    "Kurtosis": kurtosis,
}


###############################################################################
#                                   HELPERS                                   #
###############################################################################

def describe_column(dataset: pd.DataFrame, name: str) -> dict[str, float]:
    """
    Computes every statistic of the table for one column, plus the number
    of missing values, shown right after the count. The statistics only
    see the values that are there.

    @param dataset  the dataset holding the column
    @param name     the name of the column
    @return         each statistic, by label, in display order
    """
    values = column_values(dataset, name)
    statistics = {
        label: compute(values) for label, compute in STATISTICS.items()
    }

    # count goes through every row, NaN included: the whole column minus
    # the values that are there gives the missing ones.
    missing = count(dataset[name]) - count(values)
    return {"Count": statistics.pop("Count"), "Missing": missing, **statistics}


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
        column: describe_column(dataset, column) for column in columns
    }
    width = shutil.get_terminal_size().columns
    # A fixed format: a huge value (the variance of Arithmancy) would
    # otherwise switch its whole column to scientific notation.
    with pd.option_context(
        "display.max_columns", None,
        "display.width", width,
        "display.float_format", "{:.6f}".format,
    ):
        print(pd.DataFrame(statistics))


if __name__ == "__main__":
    main()
