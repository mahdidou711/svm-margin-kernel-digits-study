import numpy as np
from common import bounds


def test_margins():
    lo, hi = bounds(np.array([[0., 0.], [2., 4.]]))
    np.testing.assert_allclose(lo, [-0.1, -0.2])
    np.testing.assert_allclose(hi, [2.1, 4.2])
