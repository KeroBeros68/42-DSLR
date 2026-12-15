"""
Talks to the command line: reads the dataset given as argument, and stops
the program with a message when something goes wrong. The only module of
the toolkit allowed to exit the program.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import argparse
import os
import sys
from typing import NoReturn

import pandas as pd

from toolkit.loader import load


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

TRAINING_DATASET = "datasets/dataset_train.csv"


###############################################################################
#                                 PUBLIC API                                  #
###############################################################################

def exit_with_error(message: str) -> NoReturn:
    """
    Stops the program with exit code 1, after printing the message on the
    error output, prefixed with the name of the running script.

    @param message  what went wrong
    """
    program = os.path.basename(sys.argv[0])
    sys.exit(f"{program}: error: {message}")


def create_parser(
    description: str, default_path: str | None = None
) -> argparse.ArgumentParser:
    """
    Creates the command line parser of a program that reads a dataset, with
    its first argument, "file". The program may add its own arguments
    before parsing.

    @param description   what the program does, shown by --help
    @param default_path  the dataset used when none is given, or None to
                         make the argument required
    @return              the parser, not run yet
    """
    parser = argparse.ArgumentParser(description=description)
    if default_path is None:
        parser.add_argument("file", help="path of the CSV dataset")
    else:
        parser.add_argument(
            "file",
            nargs="?",
            default=default_path,
            help=f"path of the CSV dataset (default: {default_path})",
        )
    return parser


def positive_integer(text: str) -> int:
    """
    Reads a strictly positive whole number from the command line, for
    argparse's type=. Raises argparse.ArgumentTypeError otherwise, which
    argparse shows as a usage error.

    @param text  the argument as typed
    @return      its value
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def load_or_exit(path: str) -> pd.DataFrame:
    """
    Loads a dataset, or stops the program with a message if it cannot.

    @param path  the path of the CSV file
    @return      the loaded dataset
    """
    try:
        return load(path)
    except (OSError, ValueError) as error:
        exit_with_error(str(error))


def load_dataset(
    description: str, default_path: str | None = None
) -> pd.DataFrame:
    """
    Reads the path of the dataset from the command line, then loads it: the
    shortcut for programs that take no other argument. Stops the program if
    the file cannot be loaded; argparse itself stops it, with exit code 2,
    if the arguments are wrong.

    @param description   what the program does, shown by --help
    @param default_path  the dataset used when none is given, or None to
                         make the argument required
    @return              the loaded dataset
    """
    args = create_parser(description, default_path).parse_args()
    return load_or_exit(args.file)
