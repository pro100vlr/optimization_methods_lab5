from aco import aco_r
from common import Evaluations, search_bounds
from nelder_mead import nelder_mead


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Последовательный гибрид: ACOR -> Нелдер-Мид."""
    if constraints:
        raise NotImplementedError('Вариант 8 не содержит дополнительных ограничений')
    search_bounds(bounds, max_nfe)
    global_nfe = params.pop('global_nfe', 60)
    nm_step = params.pop('nm_step', 0.5)
    if global_nfe < 1:
        raise ValueError('global_nfe должен быть положительным')

    evaluate = Evaluations(f, max_nfe)
    # оставляем не менее трех вычислений на начальный симплекс, если возможно
    global_budget = min(global_nfe, max(1, max_nfe - 3))
    global_result = aco_r(evaluate, bounds, max_nfe=global_budget,
                          seed=seed, **params)

    switches = []
    if evaluate.remaining:
        # передаем лучшую точку архива локальному методу
        switches.append(evaluate.nfe)
        nelder_mead(evaluate, global_result['x'], bounds,
                    max_nfe=evaluate.remaining, step=nm_step)

    return dict(evaluate.result(), switches=switches,
                snapshots=global_result['snapshots'],
                snapshot_nfe=global_result['snapshot_nfe'])
