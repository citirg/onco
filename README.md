# Orangutan Nest-Circling Optimizer (ONCO) for Multilayer Perceptron Optimization in IoT Traffic Classification and Attack Detection Using the RT-IoT2022 Dataset

Official implementation of ONCO (Orangutan Nest-Circling Optimizer) and the experiment scripts for the paper above. The algorithm is described in the paper; please see [Citation](#citation).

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
```

## Examples

```bash
python examples/benchmark_demo.py   # benchmark functions
python examples/mlp_demo.py         # MLP weight training
```

The `experiments/` folder contains the scripts that reproduce the results in the paper.

## Running the tests

```bash
pip install pytest
pytest
```

## Citation

If you use this code, please cite the paper (draft, under review).

**IEEE:**

A. Noveolyn, A. F. J. Subkhan, F. I. Ramadhan, M. Arrezik, M. R. Naufal, S. Gajula, A. G. Putrada, A. S. Kurniasari, and G. M. Firdaus, "Orangutan Nest-Circling Optimizer (ONCO) for Multilayer Perceptron Optimization in IoT Traffic Classification and Attack Detection Using the RT-IoT2022 Dataset," *International Journal on Information and Communication Technology (IJoICT)*, 2026, under review.

**BibTeX:**

```bibtex
@article{noveolyn2026onco,
  title   = {Orangutan Nest-Circling Optimizer ({ONCO}) for Multilayer Perceptron Optimization in {IoT} Traffic Classification and Attack Detection Using the {RT-IoT2022} Dataset},
  author  = {Noveolyn, Ameta and Subkhan, Atalah Fairuz Javier and Ramadhan, Fajril Ikhsan and Arrezik, Mikal and Naufal, Muhammad Radithya and Gajula, Sreenivasulu and Putrada, Aji Gautama and Kurniasari, Andi Shafiradyah and Firdaus, Gian Maxmillian},
  journal = {International Journal on Information and Communication Technology (IJoICT)},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT
