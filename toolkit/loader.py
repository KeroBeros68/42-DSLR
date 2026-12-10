"""Loads a dataset and gives access to its numeric columns."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError


###############################################################################
#                                 PUBLIC API                                  #
###############################################################################

def load(path: str) -> pd.DataFrame:
    """
    Reads a CSV dataset, using its Index column to label the rows.
    Raises OSError if the file cannot be read, and ValueError if it is
    empty, malformed or has no Index column.

    @param path  the path of the CSV file
    @return      the dataset, missing values included
    """
    try:
        dataset = pd.read_csv(path, index_col="Index")
    except EmptyDataError:
        raise ValueError("dataset is empty")
    return dataset


def numeric_columns(dataset: pd.DataFrame) -> list[str]:
    """
    Lists the columns that hold numbers, leaving out the empty ones.

    @param dataset  the dataset to inspect
    @return         the names of the numeric columns, in file order
    """
    numeric = dataset.select_dtypes("number")
    non_empty = numeric.dropna(axis=1, how="all")
    return non_empty.columns.to_list()


def column_values(dataset: pd.DataFrame, name: str) -> np.ndarray:
    """
    Extracts the values of one numeric column, without the missing ones.
    Raises KeyError if the column does not exist.

    @param dataset  the dataset to read from
    @param name     the name of the column
    @return         its values, with no NaN
    """
    column = dataset[name]
    return column.dropna().to_numpy()
