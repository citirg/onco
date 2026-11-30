"""Run ONCO on the standard benchmark functions."""

import numpy as np

from onco import onco
from onco.benchmarks import SUITE

DIM, POP, ITERS, RUNS = 30, 30, 500, 5

print(f"ONCO, dim={DIM}, pop={POP}, iters={ITERS}, runs={RUNS}")
print(f"{'function':<12}{'mean':>14}{'std':>14}{'best':>14}")
for name, (f, lb, ub) in SUITE.items():
    vals = [onco(f, lb, ub, dim=DIM, pop_size=POP, max_iter=ITERS, seed=s).fun
            for s in range(RUNS)]
    print(f"{name:<12}{np.mean(vals):>14.4e}{np.std(vals):>14.4e}{np.min(vals):>14.4e}")
