"""
Prepares the scores before they reach the model: puts every course on the
same scale, fills in the missing scores, and builds the matrix the model
reads. Training and prediction must prepare the data the same way, so both
go through this module.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from collections.abc import Collection
import math

import numpy as np
import pandas as pd


###############################################################################
#                                 PUBLIC API                                  #
###############################################################################

def standardize(
    values: Collection[float], mean: float, spread: float
) -> np.ndarray:
    """
    Centers and scales the scores of one course: each score becomes its
    distance to the mean, counted in standard deviations. A missing score
    becomes 0, the mean, so that it pushes the prediction neither way.
    The mean and spread must come from the training set, also when
    predicting. Raises ValueError if the spread is not a positive number.

    @param values  the scores of the course, missing ones as NaN
    @param mean    the mean of the course in the training set
    @param spread  the standard deviation of the course in the training set
    @return        the standardized scores, with no NaN
    """
    if math.isnan(spread) or spread <= 0:
        raise ValueError(f"cannot standardize with a spread of {spread}")

    scores = np.asarray(values, dtype=float)
    standardized = (scores - mean) / spread
    return np.where(np.isnan(scores), 0.0, standardized)


def build_inputs(
    dataset: pd.DataFrame,
    features: list[str],
    scaling: dict[str, dict[str, float]],
) -> np.ndarray:
    """
    Builds X, the matrix the model reads: one row per student, a first
    column of 1 for the fictitious score x0 that carries theta0, then one
    column per feature, standardized with the training statistics. The
    dataset itself is left untouched. Raises KeyError if a feature is
    missing from the dataset or from the scaling.

    @param dataset   the students, with their raw scores
    @param features  the courses to use, in the order of the weights
    @param scaling   the "mean" and "std" of each course in the training set
    @return          X, of shape (students, 1 + features)
    """
    columns = [
        standardize(
            dataset[feature],
            scaling[feature]["mean"],
            scaling[feature]["std"],
        )
        for feature in features
    ]
    return np.column_stack([np.ones(len(dataset)), *columns])
