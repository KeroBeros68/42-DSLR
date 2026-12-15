"""Unit tests of the command line helpers in toolkit/cli.py."""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import argparse
import contextlib
import io
import unittest

from toolkit.cli import positive_integer


###############################################################################
#                                    TESTS                                    #
###############################################################################

####################### POSITIVE INTEGER #######################

class TestPositiveInteger(unittest.TestCase):
    """Checks the reading of a batch size or a number of epochs."""

    def test_reads_a_whole_number(self) -> None:
        self.assertEqual(positive_integer("32"), 32)

    def test_one_is_the_smallest_accepted(self) -> None:
        self.assertEqual(positive_integer("1"), 1)

    def test_zero_and_negative_are_refused(self) -> None:
        for text in ("0", "-3"):
            with self.subTest(text=text):
                with self.assertRaises(argparse.ArgumentTypeError):
                    positive_integer(text)

    def test_not_a_whole_number_is_refused(self) -> None:
        for text in ("abc", "2.5", ""):
            with self.subTest(text=text):
                with self.assertRaises(argparse.ArgumentTypeError):
                    positive_integer(text)

    def test_message_names_the_value(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError) as caught:
            positive_integer("-3")
        self.assertIn("-3", str(caught.exception))

    def test_argparse_turns_a_refusal_into_a_usage_error(self) -> None:
        # Exit status 2 and a message, not a traceback.
        parser = argparse.ArgumentParser()
        parser.add_argument("--batch-size", type=positive_integer)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            with self.assertRaises(SystemExit) as caught:
                parser.parse_args(["--batch-size", "0"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("must be at least 1", errors.getvalue())

    def test_argparse_gives_the_value_as_a_number(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--batch-size", type=positive_integer)
        arguments = parser.parse_args(["--batch-size", "8"])
        self.assertEqual(arguments.batch_size, 8)
        self.assertIsNone(parser.parse_args([]).batch_size)


###############################################################################
#                                    MAIN                                     #
###############################################################################

if __name__ == "__main__":
    unittest.main()
