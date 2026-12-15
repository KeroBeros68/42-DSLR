"""Unit tests of the statistics table of describe.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import math
import unittest

import pandas as pd

from describe import STATISTICS, describe_column


###############################################################################
#                                   HELPERS                                   #
###############################################################################

# Potions misses two scores out of five, Flying none, Empty all of them.
STUDENTS = pd.DataFrame(
    {
        "Potions": [4.0, None, 8.0, None, 6.0],
        "Flying": [10.0, -20.0, 30.0, 0.0, 5.0],
        "Empty": [None] * 5,
    },
    index=[10, 11, 12, 13, 14],
)


###############################################################################
#                                    TESTS                                    #
###############################################################################

####################### DESCRIBE COLUMN ########################

class TestDescribeColumn(unittest.TestCase):
    """Checks the statistics of one column, and its missing values."""

    def test_missing_comes_right_after_count(self) -> None:
        labels = list(describe_column(STUDENTS, "Potions"))
        others = [label for label in STATISTICS if label != "Count"]
        self.assertEqual(labels, ["Count", "Missing", *others])

    def test_counts_present_and_missing_values(self) -> None:
        described = describe_column(STUDENTS, "Potions")
        self.assertEqual(described["Count"], 3)
        self.assertEqual(described["Missing"], 2)

    def test_count_and_missing_add_up_to_the_rows(self) -> None:
        for name in STUDENTS:
            with self.subTest(column=name):
                described = describe_column(STUDENTS, name)
                self.assertEqual(
                    described["Count"] + described["Missing"], len(STUDENTS)
                )

    def test_full_column_has_zero_missing(self) -> None:
        self.assertEqual(describe_column(STUDENTS, "Flying")["Missing"], 0)

    def test_statistics_ignore_the_missing_values(self) -> None:
        # Only 4, 8 and 6 count: a NaN would turn every result into NaN.
        described = describe_column(STUDENTS, "Potions")
        self.assertEqual(described["Mean"], 6)
        self.assertEqual(described["Min"], 4)
        self.assertEqual(described["Max"], 8)
        self.assertEqual(described["Range"], 4)

    def test_each_statistic_comes_from_the_toolkit(self) -> None:
        values = [10.0, -20.0, 30.0, 0.0, 5.0]
        described = describe_column(STUDENTS, "Flying")
        for label, compute in STATISTICS.items():
            with self.subTest(statistic=label):
                self.assertAlmostEqual(described[label], compute(values))

    def test_hand_computed_spread(self) -> None:
        # Mean 5, deviations 5, -25, 25, -5, 0: squared sum 1300 / 4.
        described = describe_column(STUDENTS, "Flying")
        self.assertAlmostEqual(described["Variance"], 325)
        self.assertAlmostEqual(described["Std"], math.sqrt(325))

    def test_empty_column_is_all_missing(self) -> None:
        described = describe_column(STUDENTS, "Empty")
        self.assertEqual(described["Count"], 0)
        self.assertEqual(described["Missing"], 5)
        self.assertTrue(math.isnan(described["Mean"]))
        self.assertTrue(math.isnan(described["Kurtosis"]))

    def test_unknown_column_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            describe_column(STUDENTS, "Astronomy")

    def test_dataset_is_not_modified(self) -> None:
        students = STUDENTS.copy()
        describe_column(students, "Potions")
        pd.testing.assert_frame_equal(students, STUDENTS)


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
