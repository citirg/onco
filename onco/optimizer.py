"""Orangutan Nest-Circling Optimizer (ONCO).

ONCO is a population-based metaheuristic for continuous minimization.
It is a variant of the Orangutan Optimization Algorithm (OOA) by
Hamadneh et al. (2025) with three modifications:

1. Roaming foraging (exploration): an orangutan moves toward a randomly
   selected member of the population,

       x_new = x_i + r1 * (x_rand - r2 * x_i).

2. Nest circling (exploitation): an orangutan builds its nest around the
   best nest found so far, approaching it from various angles,

       x_new = x_best + r3 * (x_best - x_i) * cos(2 * pi * r4).

   The circular term is motivated by the way orangutans bend branches
   inward toward a central point from several directions when they build
   a nest (van Casteren et al., PNAS 2012). Centering the circle on the
   global best is an algorithmic choice to intensify exploitation; real
   orangutans build their own nests independently.

3. Stochastic phase switch: for each individual and iteration, foraging
   is applied with probability p and nest circling otherwise.

Every candidate is clipped to the bounds and accepted greedily (only if
it improves the individual's fitness).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import numpy as np

ArrayLike = Union[float, Sequence[float], np.ndarray]


@dataclass
class ONCOResult:
    """Result of an ONCO run."""

    x: np.ndarray            # best solution found
    fun: float               # objective value at ``x``
    history: np.ndarray      # best objective value after each iteration
    nfev: int                # number of objective function evaluations
    nit: int                 # number of iterations performed
    population: np.ndarray = field(repr=False)   # final population
    fitness: np.ndarray = field(repr=False)      # final population fitness


def _as_bounds(lb: ArrayLike, ub: ArrayLike, dim: Optional[int]) -> tuple:
    lb = np.atleast_1d(np.asarray(lb, dtype=float))
    ub = np.atleast_1d(np.asarray(ub, dtype=float))
    if dim is None:
        dim = max(lb.size, ub.size)
    lb = np.broadcast_to(lb, (dim,)).copy()
    ub = np.broadcast_to(ub, (dim,)).copy()
    if np.any(ub <= lb):
        raise ValueError("every upper bound must be greater than the lower bound")
    return lb, ub, dim


def onco(
    func: Callable[[np.ndarray], float],
    lb: ArrayLike,
    ub: ArrayLike,
    dim: Optional[int] = None,
    pop_size: int = 30,
    max_iter: int = 100,
    p: float = 0.5,
    seed: Optional[int] = None,
    x0: Optional[np.ndarray] = None,
    callback: Optional[Callable[[int, np.ndarray, float], None]] = None,
    verbose: bool = False,
) -> ONCOResult:
    """Minimize ``func`` with the Orangutan Nest-Circling Optimizer.

    Parameters
    ----------
    func : callable
        Objective ``f(x) -> float`` to be minimized, with ``x`` a 1-D array.
    lb, ub : float or array-like
        Lower and upper bounds (scalars are broadcast to ``dim``).
    dim : int, optional
        Problem dimension. Inferred from the bounds when omitted.
    pop_size : int
        Number of orangutans (candidate solutions).
    max_iter : int
        Number of iterations.
    p : float
        Probability of the roaming-foraging (exploration) phase; nest
        circling (exploitation) is applied with probability ``1 - p``.
    seed : int, optional
        Seed of the random number generator.
    x0 : array, optional
        Initial solution(s) of shape ``(dim,)`` or ``(k, dim)`` placed in the
        initial population; the rest is sampled uniformly within the bounds.
    callback : callable, optional
        Called as ``callback(t, x_best, f_best)`` after every iteration.
    verbose : bool
        Print the best objective value every 10 % of the iterations.

    Returns
    -------
    ONCOResult
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if pop_size < 2:
        raise ValueError("pop_size must be at least 2")

    rng = np.random.default_rng(seed)
    lb, ub, dim = _as_bounds(lb, ub, dim)

    # Initialization: x_ij = lb_j + r (ub_j - lb_j)
    X = lb + rng.random((pop_size, dim)) * (ub - lb)
    if x0 is not None:
        x0 = np.atleast_2d(np.asarray(x0, dtype=float))[:pop_size]
        X[: len(x0)] = np.clip(x0, lb, ub)
    F = np.array([func(x) for x in X], dtype=float)
    nfev = pop_size

    ib = int(np.argmin(F))
    x_best, f_best = X[ib].copy(), float(F[ib])
    history = np.empty(max_iter)

    for t in range(max_iter):
        for i in range(pop_size):
            if rng.random() < p:
                # Roaming foraging (exploration) toward a random member j != i
                j = rng.integers(pop_size - 1)
                j += j >= i
                r1, r2 = rng.random(dim), rng.random(dim)
                x_new = X[i] + r1 * (X[j] - r2 * X[i])
            else:
                # Nest circling (exploitation) around the best nest
                r3, r4 = rng.random(dim), rng.random(dim)
                x_new = x_best + r3 * (x_best - X[i]) * np.cos(2.0 * np.pi * r4)

            x_new = np.clip(x_new, lb, ub)
            f_new = float(func(x_new))
            nfev += 1

            if f_new < F[i]:              # greedy acceptance
                X[i], F[i] = x_new, f_new
                if f_new < f_best:
                    x_best, f_best = x_new.copy(), f_new

        history[t] = f_best
        if callback is not None:
            callback(t, x_best, f_best)
        if verbose and (t % max(1, max_iter // 10) == 0 or t == max_iter - 1):
            print(f"iter {t + 1:5d}/{max_iter}  best = {f_best:.6e}")

    return ONCOResult(x=x_best, fun=f_best, history=history, nfev=nfev,
                      nit=max_iter, population=X, fitness=F)
