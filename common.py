import numpy as np


def search_bounds(bounds, max_nfe):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all():
        raise ValueError('Нужны конечные границы двух координат')
    lower, upper = bounds.T
    if np.any(lower >= upper) or max_nfe < 1:
        raise ValueError('Некорректные границы или бюджет NFE')
    return lower, upper


class Evaluations:
    """Счетчик вызовов функции и история лучшего решения."""

    def __init__(self, f, max_nfe):
        self.f = f
        self.max_nfe = max_nfe
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        self.trajectory = []
        self.trajectory_nfe = []

    @property
    def nfe(self):
        return len(self.history)

    @property
    def remaining(self):
        return self.max_nfe - self.nfe

    def __call__(self, x):
        if self.remaining <= 0:
            raise RuntimeError('Бюджет NFE исчерпан')
        value = float(self.f(x))
        if self.best_x is None or value < self.best_f:
            self.best_x = x.copy()
            self.best_f = value
            self.trajectory.append(x.copy())
            self.trajectory_nfe.append(self.nfe + 1)
        self.history.append(self.best_f)
        return value

    def result(self):
        return dict(x=self.best_x, f=self.best_f, nfe=self.nfe,
                    history=self.history, trajectory=self.trajectory,
                    trajectory_nfe=self.trajectory_nfe)
