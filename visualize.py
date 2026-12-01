import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import METHODS, TARGET


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_plots(problem, rows, examples, folder):
    folder.mkdir(parents=True, exist_ok=True)
    floor = 1e-30  # логарифм нуля не определен, только для графиков

    fig, ax = plt.subplots(figsize=(8, 5))
    errors = [[max(row['error'], floor) for row in rows if row['algorithm'] == method]
              for method in METHODS]
    ax.boxplot(errors)
    ax.set_xticks(range(1, len(METHODS) + 1), METHODS)
    ax.set_yscale('log')
    ax.set_ylabel('Абсолютная ошибка')
    ax.set_title('Распределение ошибок')
    ax.grid(axis='y', alpha=0.25)
    save(fig, folder / 'boxplot_errors.png')

    for limit, name in [(None, 'convergence.png'), (300, 'convergence_zoom.png')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, result in examples.items():
            errors = np.abs(np.asarray(result['history']) - problem['f_star'])
            ax.plot(np.arange(1, len(errors) + 1), np.maximum(errors, floor), label=method)
        for switch in examples['Гибрид']['switches']:
            ax.axvline(switch, color='black', linestyle='--', label='Переход к Нелдеру-Миду')
        ax.axhline(TARGET, color='gray', linestyle=':', label='Порог ошибки')
        ax.set_yscale('log')
        if limit:
            ax.set_xlim(1, limit)
        ax.set(xlabel='NFE', ylabel='Лучшая ошибка', title='Сходимость, seed=1')
        ax.grid(alpha=0.25)
        ax.legend()
        save(fig, folder / name)

    (a, b), (c, d) = problem['bounds']
    x, y = np.meshgrid(np.linspace(a, b, 180), np.linspace(c, d, 180))
    z = np.array([problem['func'](point) for point in zip(x.ravel(), y.ravel())]).reshape(x.shape)
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(x, y, z, cmap='viridis')
    ax.set(xlabel='x1', ylabel='x2', zlabel='f(x)', title='Поверхность функции')
    save(fig, folder / 'surface.png')

    filenames = ('trajectory_aco.png', 'trajectory_nm.png', 'trajectory_hybrid.png')
    for method, filename in zip(METHODS, filenames):
        result = examples[method]
        trajectory = np.asarray(result['trajectory'])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.contour(x, y, np.log10(z + 1), levels=22, cmap='Greys')
        ax.plot(trajectory[:, 0], trajectory[:, 1], '.-', label='Лучшие точки')
        ax.scatter(*trajectory[0], marker='o', label='Начало')
        ax.scatter(*result['x'], marker='*', s=100, label='Результат')
        ax.set(xlim=(a, b), ylim=(c, d), xlabel='x1', ylabel='x2', title=method + ', seed=1')
        ax.set_aspect('equal')
        ax.legend()
        save(fig, folder / filename)
