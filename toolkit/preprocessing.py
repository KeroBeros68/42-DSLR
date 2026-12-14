"""
Prepares the scores before they reach the model: puts every course on the
same scale, and fills in the missing scores.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from collections.abc import Collection
import math

import numpy as np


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
