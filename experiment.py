import argparse
import csv
from pathlib import Path

import numpy as np

from functions import FUNCTIONS
from run import METHODS, run_method, result_row
from visualize import draw_plots


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(method, rows):
    errors = [row['error'] for row in rows]
    values = [row['f'] for row in rows]
    reached = [row['nfe_to_target'] for row in rows if row['nfe_to_target'] is not None]
    return dict(algorithm=method, runs=len(rows),
                f_best=min(values), f_worst=max(values),
                error_mean=np.mean(errors), error_median=np.median(errors),
                success_rate=np.mean([row['success'] for row in rows]),
                time_mean_sec=np.mean([row['time_sec'] for row in rows]),
                nfe_total_mean=np.mean([row['nfe_total'] for row in rows]),
                nfe_to_target_mean=np.mean(reached) if reached else None)


def experiment(problem, runs=30, max_nfe=10000, output=None):
    output = Path(output) if output else Path(__file__).resolve().parent / 'res'
    output.mkdir(parents=True, exist_ok=True)
    rows, summary, histories, examples = [], [], {}, {}

    for method in METHODS:
        method_rows = []
        for seed in range(1, runs + 1):
            result = run_method(method, problem, seed, max_nfe)
            method_rows.append(result_row(method, seed, result, problem))
            histories[f'{method}_{seed}'] = result['history']
            # одинаковый seed для демонстрации всех трех методов
            if seed == 1:
                examples[method] = result
        rows.extend(method_rows)
        summary.append(summarize(method, method_rows))
        print(summary[-1])

    save_csv(output / 'results.csv', rows)
    save_csv(output / 'summary.csv', summary)
    np.savez_compressed(output / 'histories.npz', **histories)
    draw_plots(problem, rows, examples, output / 'img')
    print(f'Результаты сохранены: {output}')


def main():
    parser = argparse.ArgumentParser(description='Сравнение трех методов')
    parser.add_argument('--func', choices=FUNCTIONS, default='himmelblau')
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--max-nfe', type=int, default=10000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs должен быть положительным')
    experiment(FUNCTIONS[args.func], args.runs, args.max_nfe, args.output)


if __name__ == '__main__':
    main()
