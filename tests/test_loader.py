"""Unit tests of the dataset loading functions in toolkit/loader.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

from pathlib import Path
import tempfile
import unittest

import numpy as np

from toolkit import loader


###############################################################################
#                                   HELPERS                                   #
###############################################################################

# House is text, Potions misses a value and Empty misses all of them.
SAMPLE = """\
Index,House,Potions,Flying,Empty
10,Ravenclaw,3.5,-26.5,
11,Slytherin,,-113.5,
12,Gryffindor,7.25,40,
"""

# Houses in no particular order, two students in Slytherin, one without
# a house, and no Hufflepuff at all.
HOUSES_SAMPLE = """\
Index,Hogwarts House,Potions
0,Slytherin,9.5
1,Gryffindor,3
2,,5
3,Ravenclaw,7
4,Slytherin,10
"""


class LoaderTestCase(unittest.TestCase):
    """Gives each test a temporary folder to write its CSV files in."""

    def setUp(self) -> None:
        """Creates the folder, deleted when the test ends."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write_csv(self, content: str) -> str:
        """
        Writes a CSV file in the temporary folder.

        @param content  the text of the file
        @return         the path of the file
        """
        path = self.folder / "dataset.csv"
        path.write_text(content, encoding="utf-8")
        return str(path)


###############################################################################
#                                    TESTS                                    #
###############################################################################

############################# LOAD #############################

class TestLoad(LoaderTestCase):
    """Checks the reading of the file, and the errors it can raise."""

    def test_index_labels_the_rows(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        self.assertEqual(dataset.index.to_list(), [10, 11, 12])
        self.assertNotIn("Index", dataset.columns)

    def test_incomplete_rows_are_kept(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        self.assertEqual(dataset.shape, (3, 4))

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(OSError):
            loader.load(str(self.folder / "missing.csv"))

    def test_folder_raises(self) -> None:
        with self.assertRaises(OSError):
            loader.load(str(self.folder))

    def test_invalid_content_raises(self) -> None:
        contents = {
            "empty file": "",
            "no Index column": "A,B\n1,2\n",
            "too many fields": "Index,A\n0,1\n1,2,3,4\n",
        }
        for case, content in contents.items():
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    loader.load(self.write_csv(content))


####################### NUMERIC COLUMNS ########################

class TestNumericColumns(LoaderTestCase):
    """Checks which columns are considered numeric."""

    def test_text_and_empty_columns_are_left_out(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        self.assertEqual(
            loader.numeric_columns(dataset), ["Potions", "Flying"]
        )

    def test_partly_numeric_column_is_left_out(self) -> None:
        dataset = loader.load(self.write_csv("Index,A,B\n0,1,1\n1,x,2\n"))
        self.assertEqual(loader.numeric_columns(dataset), ["B"])

    def test_header_only(self) -> None:
        dataset = loader.load(self.write_csv("Index,A,B\n"))
        self.assertEqual(loader.numeric_columns(dataset), [])


######################## COLUMN VALUES #########################

class TestColumnValues(LoaderTestCase):
    """Checks the extraction of one column."""

    def test_missing_values_are_removed(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        values = loader.column_values(dataset, "Potions")
        self.assertEqual(values.tolist(), [3.5, 7.25])

    def test_other_columns_do_not_remove_values(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        values = loader.column_values(dataset, "Flying")
        self.assertEqual(values.tolist(), [-26.5, -113.5, 40])

    def test_returns_an_array(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        values = loader.column_values(dataset, "Potions")
        self.assertIsInstance(values, np.ndarray)

    def test_unknown_column_raises(self) -> None:
        dataset = loader.load(self.write_csv(SAMPLE))
        with self.assertRaises(KeyError):
            loader.column_values(dataset, "Quidditch")


######################## SPLIT BY HOUSE ########################

class TestSplitByHouse(LoaderTestCase):
    """Checks the grouping of the students by Hogwarts house."""

    def test_houses_are_sorted(self) -> None:
        dataset = loader.load(self.write_csv(HOUSES_SAMPLE))
        students_per_house = loader.split_by_house(dataset)
        self.assertEqual(
            list(students_per_house), ["Gryffindor", "Ravenclaw", "Slytherin"]
        )

    def test_each_student_is_in_its_house(self) -> None:
        dataset = loader.load(self.write_csv(HOUSES_SAMPLE))
        students_per_house = loader.split_by_house(dataset)
        indexes = {
            house: students.index.to_list()
            for house, students in students_per_house.items()
        }
        self.assertEqual(
            indexes, {"Gryffindor": [1], "Ravenclaw": [3], "Slytherin": [0, 4]}
        )

    def test_students_without_a_house_are_left_out(self) -> None:
        dataset = loader.load(self.write_csv(HOUSES_SAMPLE))
        students_per_house = loader.split_by_house(dataset)
        split_count = sum(
            len(students) for students in students_per_house.values()
        )
        self.assertEqual(split_count, 4)

    def test_all_columns_are_kept(self) -> None:
        dataset = loader.load(self.write_csv(HOUSES_SAMPLE))
        students_per_house = loader.split_by_house(dataset)
        for house, students in students_per_house.items():
            with self.subTest(house=house):
                self.assertEqual(
                    students.columns.to_list(), dataset.columns.to_list()
                )

    def test_missing_house_column_raises(self) -> None:
        # SAMPLE names its column House, not Hogwarts House.
        dataset = loader.load(self.write_csv(SAMPLE))
        with self.assertRaises(ValueError):
            loader.split_by_house(dataset)

    def test_empty_house_column_raises(self) -> None:
        contents = {
            # Like the test set: the column exists but holds no house.
            "no house filled in": "Index,Hogwarts House,Potions\n0,,1\n1,,2\n",
            "header only": "Index,Hogwarts House,Potions\n",
        }
        for case, content in contents.items():
            with self.subTest(case=case):
                dataset = loader.load(self.write_csv(content))
                with self.assertRaises(ValueError):
                    loader.split_by_house(dataset)


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
