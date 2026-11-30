import numpy as np
import pytest

from onco import onco
from onco.benchmarks import sphere


def test_beats_random_search():
    dim, pop, iters = 10, 20, 200
    for seed in range(5):
        res = onco(sphere, -100, 100, dim=dim, pop_size=pop, max_iter=iters, seed=seed)
        rng = np.random.default_rng(seed)
        rs = min(sphere(x) for x in rng.uniform(-100, 100, (res.nfev, dim)))
        assert res.fun < rs
        assert res.x.shape == (dim,)


def test_history_monotone_and_counts():
    res = onco(sphere, -10, 10, dim=5, pop_size=10, max_iter=50, seed=1)
    assert np.all(np.diff(res.history) <= 0)
    assert res.nfev == 10 + 10 * 50
    assert res.nit == 50


def test_bounds_respected():
    lb, ub = np.array([1.0, -2.0, 0.5]), np.array([3.0, 2.0, 4.0])
    res = onco(sphere, lb, ub, pop_size=10, max_iter=30, seed=2)
    assert np.all(res.population >= lb) and np.all(res.population <= ub)
    assert np.allclose(res.x, [1.0, 0.0, 0.5], atol=1e-3)


def test_reproducible_with_seed():
    a = onco(sphere, -5, 5, dim=4, max_iter=20, seed=7)
    b = onco(sphere, -5, 5, dim=4, max_iter=20, seed=7)
    assert a.fun == b.fun and np.array_equal(a.x, b.x)


@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_invalid_p(p):
    with pytest.raises(ValueError):
        onco(sphere, -1, 1, dim=2, p=p)
