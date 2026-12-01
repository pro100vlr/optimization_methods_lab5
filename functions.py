
import numpy as np


HIMMELBLAU_BOUNDS = [(-5.0, 5.0), (-5.0, 5.0)]

HIMMELBLAU_MINIMA = np.array([
    [3.0, 2.0],
    [-2.805118, 3.131312],
    [-3.779310, -3.283186],
    [3.584428, -1.848126],
])

HIMMELBLAU_F_STAR = 0.0


def himmelblau(x):
    x1, x2 = np.asarray(x, dtype=float)

    return float(
        (x1**2 + x2 - 11)**2
        + (x1 + x2**2 - 7)**2
    )


FUNCTIONS = {
    "himmelblau": {
        "func": himmelblau,
        "bounds": HIMMELBLAU_BOUNDS,
        "f_star": HIMMELBLAU_F_STAR,
        "minima": HIMMELBLAU_MINIMA,
    }
}
