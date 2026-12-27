import numpy as np

from .. import missing as __getattr__  # noqa: F401


class coo_matrix:
    """only what `connected_components` needs: which cells are filled"""

    def __init__(self, filled, shape):
        self.data, (self.row, self.col) = filled
        self.shape = shape
        self.row, self.col = np.asarray(self.row), np.asarray(self.col)
