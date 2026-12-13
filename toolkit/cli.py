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


def load_dataset(
    description: str, default_path: str | None = None
) -> pd.DataFrame:
    """
    Reads the path of the dataset from the command line, then loads it.
    Stops the program if the file cannot be loaded; argparse itself stops
    it, with exit code 2, if the arguments are wrong.

    @param description   what the program does, shown by --help
    @param default_path  the dataset used when none is given, or None to
                         make the argument required
    @return              the loaded dataset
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
    args = parser.parse_args()

    try:
        return load(args.file)
    except (OSError, ValueError) as error:
        exit_with_error(str(error))
