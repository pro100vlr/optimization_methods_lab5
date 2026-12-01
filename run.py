import argparse
from time import perf_counter

import numpy as np

from aco import aco_r
from functions import FUNCTIONS
from nelder_mead import nelder_mead
from optimizer import optimize


METHODS = ('ACOR', 'Нелдер-Мид', 'Гибрид')
TARGET = 1e-4


def run_method(method, problem, seed, max_nfe=10000, **params):
    f, bounds = problem['func'], problem['bounds']
    start = perf_counter()
    if method == 'ACOR':
        result = aco_r(f, bounds, max_nfe, seed)
    elif method == 'Нелдер-Мид':
        lower, upper = np.asarray(bounds).T
        x0 = np.random.default_rng(seed).uniform(lower, upper)
        result = nelder_mead(f, x0, bounds, max_nfe)
    elif method == 'Гибрид':
        result = optimize(f, bounds, max_nfe, seed, **params)
    else:
        raise ValueError(f'Неизвестный метод: {method}')
    result['time_sec'] = perf_counter() - start
    return result


def result_row(method, seed, result, problem):
    error = abs(result['f'] - problem['f_star'])
    reached = np.flatnonzero(np.abs(np.asarray(result['history']) - problem['f_star']) <= TARGET)
    return dict(algorithm=method, seed=seed, x1=result['x'][0], x2=result['x'][1],
                f=result['f'], error=error, nfe_total=result['nfe'],
                nfe_to_target=int(reached[0] + 1) if reached.size else None,
                success=int(error <= TARGET), time_sec=result['time_sec'])


def main():
    parser = argparse.ArgumentParser(description='Запуск алгоритма оптимизации')
    parser.add_argument('--func', choices=FUNCTIONS, default='himmelblau')
    parser.add_argument('--method', choices=['hybrid', 'aco', 'nm'], default='hybrid')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--max-nfe', type=int, default=10000)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs должен быть положительным')
    method = dict(zip(('aco', 'nm', 'hybrid'), METHODS))[args.method]
    problem = FUNCTIONS[args.func]
    for seed in range(args.seed, args.seed + args.runs):
        result = run_method(method, problem, seed, args.max_nfe)
        row = result_row(method, seed, result, problem)
        print(f"seed={seed} x=({row['x1']:.10f}, {row['x2']:.10f}) "
              f"f={row['f']:.6e} error={row['error']:.6e} "
              f"NFE={row['nfe_total']} NFE до цели={row['nfe_to_target']} "
              f"время={row['time_sec']:.6f} с")


if __name__ == '__main__':
    main()
