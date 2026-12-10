"""Unit tests of the statistics functions in toolkit/stats.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import unittest

from toolkit import stats


###############################################################################
#                                   HELPERS                                   #
###############################################################################

# Unsorted on purpose: no function may rely on the order of the values.
SAMPLE = [40, 10, 60, 20, 50, 30]


###############################################################################
#                                    TESTS                                    #
###############################################################################

############################ COUNT #############################

class TestCount(unittest.TestCase):
    """Checks the number of values."""

    def test_sample(self) -> None:
        self.assertEqual(stats.count(SAMPLE), 6)

    def test_zeros_are_counted(self) -> None:
        self.assertEqual(stats.count([0, 0, 0]), 3)

    def test_empty(self) -> None:
        self.assertEqual(stats.count([]), 0)


############################ TOTAL #############################

class TestTotal(unittest.TestCase):
    """Checks the sum of the values."""

    def test_sample(self) -> None:
        self.assertAlmostEqual(stats.total(SAMPLE), 210)

    def test_opposite_values_cancel_out(self) -> None:
        self.assertAlmostEqual(stats.total([-2.5, 2.5]), 0)

    def test_empty(self) -> None:
        self.assertEqual(stats.total([]), 0)


############################# MEAN #############################

class TestMean(unittest.TestCase):
    """Checks the arithmetic mean."""

    def test_sample(self) -> None:
        self.assertAlmostEqual(stats.mean(SAMPLE), 35)

    def test_negative_values(self) -> None:
        self.assertAlmostEqual(stats.mean([-3.5, -1.5]), -2.5)

    def test_single_value(self) -> None:
        self.assertAlmostEqual(stats.mean([5]), 5)

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(stats.mean([])))


############################# STD ##############################

class TestStd(unittest.TestCase):
    """Checks the sample standard deviation (divided by m - 1)."""

    def test_sample(self) -> None:
        self.assertAlmostEqual(stats.std(SAMPLE), math.sqrt(350))

    def test_two_values_divide_by_m_minus_one(self) -> None:
        self.assertAlmostEqual(stats.std([4, 6]), math.sqrt(2))

    def test_identical_values(self) -> None:
        self.assertAlmostEqual(stats.std([7, 7, 7]), 0)

    def test_shift_does_not_change_spread(self) -> None:
        shifted = [value - 1000 for value in SAMPLE]
        self.assertAlmostEqual(stats.std(shifted), stats.std(SAMPLE))

    def test_single_value_is_nan(self) -> None:
        self.assertTrue(math.isnan(stats.std([5])))

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(stats.std([])))


########################### MINIMUM ############################

class TestMinimum(unittest.TestCase):
    """Checks the smallest value."""

    def test_sample(self) -> None:
        self.assertAlmostEqual(stats.minimum(SAMPLE), 10)

    def test_negative_values(self) -> None:
        self.assertAlmostEqual(stats.minimum([-3.5, -1.5]), -3.5)

    def test_single_value(self) -> None:
        self.assertAlmostEqual(stats.minimum([5]), 5)

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(stats.minimum([])))


########################### MAXIMUM ############################

class TestMaximum(unittest.TestCase):
    """Checks the largest value."""

    def test_sample(self) -> None:
        self.assertAlmostEqual(stats.maximum(SAMPLE), 60)

    def test_negative_values(self) -> None:
        self.assertAlmostEqual(stats.maximum([-3.5, -1.5]), -1.5)

    def test_single_value(self) -> None:
        self.assertAlmostEqual(stats.maximum([5]), 5)

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(stats.maximum([])))


########################## PERCENTILE ##########################

class TestPercentile(unittest.TestCase):
    """Checks the percentiles, interpolated between neighbours."""

    def test_sample(self) -> None:
        expected = {0: 10, 25: 22.5, 50: 35, 75: 47.5, 100: 60}
        for percent, result in expected.items():
            with self.subTest(percent=percent):
                self.assertAlmostEqual(
                    stats.percentile(SAMPLE, percent), result
                )

    def test_uneven_gaps(self) -> None:
        self.assertAlmostEqual(
            stats.percentile([10, 15, 20, 30, 40], 90), 36
        )

    def test_exact_position_needs_no_interpolation(self) -> None:
        self.assertAlmostEqual(stats.percentile([30, 10, 20], 50), 20)

    def test_negative_values(self) -> None:
        self.assertAlmostEqual(stats.percentile([-1.5, -3.5], 50), -2.5)

    def test_single_value(self) -> None:
        for percent in (0, 50, 100):
            with self.subTest(percent=percent):
                self.assertAlmostEqual(stats.percentile([5], percent), 5)

    def test_empty_is_nan(self) -> None:
        self.assertTrue(math.isnan(stats.percentile([], 50)))

    def test_out_of_range_percent_raises(self) -> None:
        for percent in (-1, 101):
            with self.subTest(percent=percent):
                with self.assertRaises(ValueError):
                    stats.percentile(SAMPLE, percent)
                with self.assertRaises(ValueError):
                    stats.percentile([], percent)

    def test_input_is_not_modified(self) -> None:
        values = [3, 1, 2]
        stats.percentile(values, 50)
        self.assertEqual(values, [3, 1, 2])


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
