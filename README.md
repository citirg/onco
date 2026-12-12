# Orangutan Nest-Circling Optimizer (ONCO) for Multilayer Perceptron Optimization in IoT Traffic Classification and Attack Detection Using the RT-IoT2022 Dataset

Official implementation of **ONCO (Orangutan Nest-Circling Optimizer)** and the experiment scripts for the paper above (manuscript under review at the *International Journal on Information and Communication Technology* (IJoICT); see [Citation](#citation)).


ONCO is a population-based metaheuristic for continuous, bound-constrained minimization. It is a variant of the Orangutan Optimization Algorithm (OOA) [1]. Each orangutan is one candidate solution, and in each iteration it either roams to forage (exploration) or builds a nest around the best nest found so far (exploitation).

The package depends only on NumPy and works with any objective `f(x) -> float`, for example benchmark functions, engineering design problems, or the weights of a neural network.

## Installation

```bash
git clone https://github.com/citirg/onco.git
cd onco
pip install .
```

## Quick start

```python
from onco import onco
from onco.benchmarks import rastrigin

res = onco(rastrigin, lb=-5.12, ub=5.12, dim=10, pop_size=30, max_iter=500, seed=0)
print(res.fun, res.x)
print(res.history[-5:])      # best value after each iteration
```

`onco(func, lb, ub, dim=None, pop_size=30, max_iter=100, p=0.5, seed=None, x0=None, callback=None, verbose=False)` returns an `ONCOResult` with fields `x`, `fun`, `history`, `nfev`, `nit`, `population`, and `fitness`.

| Parameter | Meaning |
|---|---|
| `lb`, `ub` | Lower and upper bounds (scalar or per-dimension array) |
| `dim` | Problem dimension (inferred from the bounds if omitted) |
| `pop_size` | Number of orangutans |
| `max_iter` | Number of iterations |
| `p` | Probability of roaming foraging; nest circling is used with probability `1 - p` |
| `x0` | Optional initial solution(s) inserted into the initial population |
| `callback` | Called as `callback(t, x_best, f_best)` after each iteration |

## Algorithm

The population is initialized uniformly, $x_{i,j} = lb_j + r\,(ub_j - lb_j)$. In every iteration, each orangutan $i$ draws $r \sim U(0,1)$ and applies one of the two phases:

**Roaming foraging (exploration), if $r < p$:** move toward a randomly selected member $x_{\text{rand}}$,

$$x_i^{\text{new}} = x_i + r_1 \left(x_{\text{rand}} - r_2\, x_i\right).$$

**Nest circling (exploitation), otherwise:** build a nest around the best nest found so far, approaching it from various angles,

$$x_i^{\text{new}} = x_{\text{best}} + r_3 \left(x_{\text{best}} - x_i\right) \cos(2\pi r_4).$$

Here $r_1, \dots, r_4 \sim U(0,1)$ are drawn per dimension. The candidate is clipped to the bounds and accepted only if it improves the fitness of orangutan $i$ (greedy selection).

### Differences from OOA

| Aspect | OOA [1] | ONCO |
|---|---|---|
| Social model | Semi-solitary; learns from better members | Leader-following; nests circle the best nest |
| Foraging | Toward a food source selected from better members | Toward a randomly selected member |
| Nesting | Local search around own position with radius $(ub-lb)/t$ | Circling around $x_{\text{best}}$ with $\cos(2\pi r)$ |
| Phase schedule | Both phases for every member | Stochastic switch with probability $p$ |

### Biological motivation

When orangutans build a nest, they bend and break branches inward toward a central point from several directions and weave them into a slightly oval platform [2]. The $\cos(2\pi r_4)$ term models this approach from various angles toward a nest center. Centering every nest on $x_{\text{best}}$ is an algorithmic choice to intensify exploitation and is **not** an observed orangutan behavior: real orangutans build their own nests independently.

## Examples

```bash
python examples/benchmark_demo.py   # five benchmark functions, 30-D
python examples/mlp_demo.py         # train MLP weights on a synthetic 3-class dataset
```

`mlp_demo.py` flattens the weights and biases of a one-hidden-layer MLP into a single vector and minimizes the cross-entropy loss with ONCO; with the default settings it reaches about 91% test accuracy.

## Known limitations

Results of `examples/benchmark_demo.py` (dim = 30, 30 orangutans, 500 iterations, 5 seeds):

| Function | Mean | Std | Best |
|---|---|---|---|
| Sphere | 4.53e+02 | 3.66e+02 | 1.77e-09 |
| Rosenbrock | 1.88e+05 | 1.73e+05 | 4.60e+04 |
| Rastrigin | 1.57e+02 | 1.44e+01 | 1.32e+02 |
| Ackley | 1.72e+01 | 9.52e-01 | 1.55e+01 |
| Griewank | 5.33e+00 | 3.05e+00 | 2.13e+00 |

- **Premature convergence.** Nest circling pulls every orangutan toward the single best nest, so the population can collapse early. The large gap between the best and the mean value above shows that some runs reach the optimum while others stagnate.
- **Origin-dependent foraging.** In expectation, roaming foraging gives $\mathbb{E}[x^{\text{new}}] = \tfrac34 x_i + \tfrac12 x_{\text{rand}}$; the weights do not sum to one, so the operator is not invariant to a translation of the search space and its steps depend on the distance from the origin. Functions whose optimum lies at the origin are therefore favored; on a sphere shifted so that the optimum is at 30, results are clearly worse.
- **Stagnation of the best nest.** Nest circling samples around $x_{\text{best}}$ with a root-mean-square radius of $|x_{\text{best}} - x_i|/\sqrt{6}$. For the best orangutan this radius is zero, so the best solution only moves through foraging.

Possible improvements include a nesting radius that shrinks over iterations, as in OOA, and foraging toward better members instead of random ones.

## Reproducing the experiments

The `experiments/` folder contains the scripts for the MLP (RT-IoT2022) and benchmark experiments; see `experiments/README.md`.

## Running the tests

```bash
pip install pytest
pytest
```

## References

[1] T. Hamadneh, B. Batiha, G. M. Gharib, Z. Montazeri, F. Werner, G. Dhiman, and M. Dehghani, "Orangutan optimization algorithm: An innovative bio-inspired metaheuristic approach for solving engineering optimization problems," *International Journal of Intelligent Engineering and Systems*, vol. 18, no. 1, 2025, doi: 10.22266/ijies2025.0229.07.

[2] A. van Casteren, W. I. Sellers, S. K. S. Thorpe, S. Coward, R. H. Crompton, J. P. Myatt, and A. R. Ennos, "Nest-building orangutans demonstrate engineering know-how to produce safe, comfortable beds," *Proceedings of the National Academy of Sciences*, vol. 109, no. 18, pp. 6873–6877, 2012, doi: 10.1073/pnas.1200902109.

## Citation

If you use ONCO or these experiments, please cite the paper (draft, under review):

```bibtex
@article{noveolyn2026onco,
  title   = {Orangutan Nest-Circling Optimizer ({ONCO}) for Multilayer Perceptron Optimization in {IoT} Traffic Classification and Attack Detection Using the {RT-IoT2022} Dataset},
  author  = {Noveolyn, Ameta and Subkhan, Atalah Fairuz Javier and Ramadhan, Fajril Ikhsan and Arrezik, Mikal and Naufal, Muhammad Radithya and Gajula, Sreenivasulu and Putrada, Aji Gautama and Kurniasari, Andi Shafiradyah and Firdaus, Gian Maxmillian},
  journal = {International Journal on Information and Communication Technology (IJoICT)},
  year    = {2026},
  note    = {Under review},
  url     = {https://github.com/citirg/onco}
}
```

A Citation File Format version is provided in `CITATION.cff` (GitHub shows it under "Cite this repository").

## License

MIT
