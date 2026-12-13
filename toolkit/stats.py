"""Statistics computed by hand, on numbers that contain no NaN."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from collections.abc import Collection
import math


###############################################################################
#                                   HELPERS                                   #
###############################################################################

def _has_at_least(values: Collection[float], required: int) -> bool:
    """
    Tells whether there are enough values to compute a statistic.

    @param values    the values to count
    @param required  the smallest acceptable number of values
    @return          True if there are at least that many values
    """
    return count(values) >= required


###############################################################################
#                                 PUBLIC API                                  #
###############################################################################

######################### SIZE AND SUM #########################

def count(values: Collection[float]) -> int:
    """
    Counts the values.

    @param values  the values to count
    @return        how many there are
    """
    counter = 0

    for _ in values:
        counter += 1

    return counter


def total(values: Collection[float]) -> float:
    """
    Adds up the values.

    @param values  the values to add
    @return        their sum, 0 if there are none
    """
    result = 0.0
    for value in values:
        result += value

    return result


####################### MEAN AND SPREAD ########################

def mean(values: Collection[float]) -> float:
    """
    Computes the arithmetic mean. Returns NaN if there are no values.

    @param values  the values to average
    @return        their mean
    """
    if not _has_at_least(values, 1):
        return math.nan

    return total(values) / count(values)


def std(values: Collection[float]) -> float:
    """
    Computes the sample standard deviation, divided by m - 1 (Bessel's
    correction). Returns NaN if there are fewer than two values.

    @param values  the values to measure
    @return        their standard deviation
    """
    if not _has_at_least(values, 2):
        return math.nan

    average = mean(values)

    squared_diffs = 0.0
    for value in values:
        squared_diffs += (value - average) ** 2

    return math.sqrt(squared_diffs / (count(values) - 1))


####################### ORDER STATISTICS #######################

def minimum(values: Collection[float]) -> float:
    """
    Finds the smallest value. Returns NaN if there are no values.

    @param values  the values to search
    @return        the smallest one
    """
    if not _has_at_least(values, 1):
        return math.nan

    smallest = math.inf
    for value in values:
        if value < smallest:
            smallest = value

    return smallest


def maximum(values: Collection[float]) -> float:
    """
    Finds the largest value. Returns NaN if there are no values.

    @param values  the values to search
    @return        the largest one
    """
    if not _has_at_least(values, 1):
        return math.nan

    largest = -math.inf
    for value in values:
        if value > largest:
            largest = value

    return largest


def percentile(values: Collection[float], percent: float) -> float:
    """
    Computes a percentile, with linear interpolation between neighbours.
    Returns NaN if there are no values. Raises ValueError if percent is
    not between 0 and 100.

    @param values   the values, in any order
    @param percent  the percentile to compute, from 0 to 100
    @return         the value below which that share of the values falls
    """
    if not 0 <= percent <= 100:
        raise ValueError(f"percent must be in [0, 100], got {percent}")

    if not _has_at_least(values, 1):
        return math.nan

    sorted_values = sorted(values)
    counter = count(sorted_values)
    position = (counter - 1) * (percent / 100)

    lower_index = int(position)
    upper_index = lower_index
    if lower_index < counter - 1:
        upper_index = lower_index + 1

    lower = sorted_values[lower_index]
    upper = sorted_values[upper_index]

    fraction = position - lower_index

    return lower + fraction * (upper - lower)


################### RELATIONS BETWEEN SERIES ###################

def pearson_correlation(
    x_values: Collection[float], y_values: Collection[float]
) -> float:
    """
    Measures how linearly two series move together, from -1 (one goes
    down when the other goes up) to 1 (they go up together); 0 means no
    linear link. The series are paired by position: the i-th x and the
    i-th y belong to the same individual. Returns NaN with fewer than 2
    pairs, or if a series is constant. Raises ValueError if the series
    do not have the same length.

    @param x_values  the first series
    @param y_values  the second series, as long as the first
    @return          the correlation, between -1 and 1
    """
    if count(x_values) != count(y_values):
        raise ValueError(
            f"series must have the same length, got {count(x_values)} "
            f"and {count(y_values)}"
        )

    if not _has_at_least(x_values, 2):
        return math.nan

    x_spread = std(x_values)
    y_spread = std(y_values)
    if x_spread == 0 or y_spread == 0:
        return math.nan

    x_mean = mean(x_values)
    y_mean = mean(y_values)

    deviation_products = 0.0
    for x, y in zip(x_values, y_values):
        deviation_products += (x - x_mean) * (y - y_mean)

    # Same m - 1 as in std, so that a series against itself gives exactly 1.
    covariance = deviation_products / (count(x_values) - 1)

    return covariance / (x_spread * y_spread)
