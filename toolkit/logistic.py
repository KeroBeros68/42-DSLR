"""
The pieces of the logistic regression shared by training and prediction:
they turn the weighted scores of the students into probabilities.
"""


###############################################################################
#                                   IMPORTS                                   #
###############################################################################

import numpy as np


###############################################################################
#                                  CONSTANTS                                  #
###############################################################################

# Written by logreg_train, read by logreg_predict: the features, their
# scaling and the weights of every house.
MODEL_FILE = "model.json"


###############################################################################
#                                 PUBLIC API                                  #
###############################################################################

def sigmoid(scores: np.ndarray) -> np.ndarray:
    """
    Squeezes each score into a probability between 0 and 1: 0 gives 0.5,
    large scores get close to 1, very negative ones close to 0. Works on
    a single number as well as on an array, element by element.

    @param scores  the weighted scores, z in the formulas
    @return        the probabilities, h in the formulas
    """
    return 1 / (1 + np.exp(-scores))
