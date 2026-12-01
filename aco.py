import numpy as np

from common import Evaluations, search_bounds


def aco_r(f, bounds, max_nfe=10000, seed=None,
          archive_size=40, n_ants=20, q=0.1, xi=0.85):
    """Непрерывный муравьиный алгоритм (ACOR)."""
    lower, upper = search_bounds(bounds, max_nfe)
    if archive_size < 2 or n_ants < 1 or q <= 0 or xi <= 0:
        raise ValueError('Некорректные параметры ACOR')

    rng = np.random.default_rng(seed)
    evaluate = Evaluations(f, max_nfe)
    size = min(archive_size, max_nfe)

    # начальный архив случайных точек
    archive = rng.uniform(lower, upper, size=(size, 2))
    values = np.array([evaluate(x) for x in archive])
    order = np.argsort(values)
    archive, values = archive[order], values[order]
    snapshots = [archive.copy()]
    snapshot_nfe = [evaluate.nfe]

    # лучшие точки архива выбираются чаще
    ranks = np.arange(size)
    weights = np.exp(-0.5 * (ranks / (q * size))**2)
    weights /= weights.sum()

    while evaluate.remaining:
        candidates = []
        candidate_values = []
        for _ in range(min(n_ants, evaluate.remaining)):
            center = archive[rng.choice(size, p=weights)]
            spread = xi * np.abs(archive - center).sum(axis=0) / max(size - 1, 1)
            spread = np.maximum(spread, 1e-12 * (upper - lower))
            point = np.clip(rng.normal(center, spread), lower, upper)
            candidates.append(point)
            candidate_values.append(evaluate(point))

        # оставляем в архиве только лучшие решения
        archive = np.vstack((archive, candidates))
        values = np.concatenate((values, candidate_values))
        order = np.argsort(values)[:size]
        archive, values = archive[order], values[order]
        snapshots.append(archive.copy())
        snapshot_nfe.append(evaluate.nfe)

    return dict(evaluate.result(), archive=archive, snapshots=snapshots,
                snapshot_nfe=snapshot_nfe)
