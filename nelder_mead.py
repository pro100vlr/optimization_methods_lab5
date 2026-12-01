import numpy as np

from common import Evaluations, search_bounds


def nelder_mead(f, x0, bounds, max_nfe=1000, step=0.5,
                alpha=1.0, gamma=2.0, rho=0.5, sigma=0.5, tol=1e-8):
    """Метод Нелдера-Мида для двух переменных."""
    lower, upper = search_bounds(bounds, max_nfe)
    if step <= 0 or tol <= 0 or alpha <= 0 or gamma <= 1 or not 0 < rho < 1 or not 0 < sigma < 1:
        raise ValueError('Некорректные параметры Нелдера-Мида')
    evaluate = Evaluations(f, max_nfe)
    x0 = np.clip(np.asarray(x0, dtype=float), lower, upper)

    # строим треугольник, смещая начальную точку по каждой координате
    simplex = np.tile(x0, (3, 1))
    for i in range(2):
        right = upper[i] - x0[i]
        left = x0[i] - lower[i]
        shift = min(step, right) if right >= left else -min(step, left)
        # сохраняем положительное направление, если полный шаг помещается
        if right >= step:
            shift = step
        simplex[i + 1, i] += shift

    values = np.array([evaluate(x) for x in simplex[:max_nfe]])
    if len(values) < 3:
        return evaluate.result()

    while evaluate.remaining:
        order = np.argsort(values)
        simplex, values = simplex[order], values[order]
        if (np.max(np.linalg.norm(simplex - simplex[0], axis=1)) < tol
                and np.max(np.abs(values - values[0])) < tol):
            break
        center = simplex[:2].mean(axis=0)
        worst = simplex[-1]

        # отражение худшей вершины относительно центра двух лучших
        reflected = np.clip(center + alpha * (center - worst), lower, upper)
        f_reflected = evaluate(reflected)

        if values[0] <= f_reflected < values[1]:
            simplex[-1], values[-1] = reflected, f_reflected
            continue
        if not evaluate.remaining:
            break

        if f_reflected < values[0]:
            # расширение, если отражение дало новый минимум
            expanded = np.clip(center + gamma * (reflected - center), lower, upper)
            f_expanded = evaluate(expanded)
            if f_expanded < f_reflected:
                simplex[-1], values[-1] = expanded, f_expanded
            else:
                simplex[-1], values[-1] = reflected, f_reflected
            continue

        # внешнее или внутреннее сжатие
        outside = f_reflected < values[-1]
        point = reflected if outside else worst
        contracted = np.clip(center + rho * (point - center), lower, upper)
        f_contracted = evaluate(contracted)
        accepted = f_contracted <= f_reflected if outside else f_contracted < values[-1]
        if accepted:
            simplex[-1], values[-1] = contracted, f_contracted
            continue

        # редукция: приближаем обе вершины к лучшей
        for i in range(1, 3):
            if not evaluate.remaining:
                break
            simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
            values[i] = evaluate(simplex[i])

    return evaluate.result()
