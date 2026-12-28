"""Names for the array types used in the contracts."""

import numpy as np
from numpy.typing import NDArray

type Ints = NDArray[np.int64]
type Floats = NDArray[np.float64]
type Columns = NDArray[np.float32]
type Mask = NDArray[np.bool_]
