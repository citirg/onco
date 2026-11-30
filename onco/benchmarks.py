"""Standard benchmark functions (all have a global minimum of 0)."""

import numpy as np


def sphere(x):
    """Sphere, minimum 0 at x = 0. Usual bounds [-100, 100]."""
    x = np.asarray(x)
    return float(np.sum(x ** 2))


def rosenbrock(x):
    """Rosenbrock, minimum 0 at x = 1. Usual bounds [-30, 30]."""
    x = np.asarray(x)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def rastrigin(x):
    """Rastrigin, minimum 0 at x = 0. Usual bounds [-5.12, 5.12]."""
    x = np.asarray(x)
    return float(10.0 * x.size + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x):
    """Ackley, minimum 0 at x = 0. Usual bounds [-32, 32]."""
    x = np.asarray(x)
    n = x.size
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
                 - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / n) + 20.0 + np.e)


def griewank(x):
    """Griewank, minimum 0 at x = 0. Usual bounds [-600, 600]."""
    x = np.asarray(x)
    i = np.arange(1, x.size + 1)
    return float(np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0)


# name -> (function, lower bound, upper bound)
SUITE = {
    "sphere": (sphere, -100.0, 100.0),
    "rosenbrock": (rosenbrock, -30.0, 30.0),
    "rastrigin": (rastrigin, -5.12, 5.12),
    "ackley": (ackley, -32.0, 32.0),
    "griewank": (griewank, -600.0, 600.0),
}
