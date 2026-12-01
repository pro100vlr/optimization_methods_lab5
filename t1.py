"""Сравнение бюджетов глобального этапа для выбора параметра global_nfe."""
from functions import FUNCTIONS
from run import result_row, run_method

import numpy as np


if __name__ == '__main__':
    problem = FUNCTIONS['himmelblau']
    for budget in (60, 100, 200, 400):
        rows = [result_row('Гибрид', seed, run_method('Гибрид', problem, seed,
                           global_nfe=budget), problem) for seed in range(1, 31)]
        reached = [row['nfe_to_target'] for row in rows if row['success']]
        mean = np.mean(reached) if reached else float('nan')
        print(f'ACOR={budget}: успех {len(reached)}/30, средний NFE до цели={mean:.1f}')
