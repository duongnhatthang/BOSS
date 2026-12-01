# Representation transfer for sequential multitask linear bandits

This repository is the official implementation of "Beyond Task Diversity: Provable Representation Transfer for Sequential Multi-Task Linear Bandits" and "Efficient Algorithms for Lifelong Representation Learning in Linear Bandits Beyond Task Diversity"


## Requirements
Python 3.10

```
git clone https://github.com/duongnhatthang/BOSS.git
cd BOSS
pip install -r requirements.txt
```

## Evaluation
Interactive [Notebook](https://github.com/duongnhatthang/BOSS/blob/main/main.ipynb)

## Results

Our algorithm achieves the following performance on a synthetic dataset:


**Regret over tasks**             |  **Estimation error of B** | **Estimation error of $\theta_n$**
:-------------------------:|:-------------------------:|:-------------------------:
![](https://github.com/duongnhatthang/Serena/blob/main/figures/no_div_reg.png)  |  ![](https://github.com/duongnhatthang/Serena/blob/main/figures/no_div_B.png) |  ![](https://github.com/duongnhatthang/Serena/blob/main/figures/new_theta_smooth.png)

**Estimation error of the angle between $(\theta_n, \hat{\theta}_n)$**             |  **Regret over T, average across all tasks**
:-------------------------:|:-------------------------:
![](https://github.com/duongnhatthang/Serena/blob/main/figures/no_div_angle_smooth.png)  |  ![](https://github.com/duongnhatthang/Serena/blob/main/figures/no_div_reg_T.png)


## Contributing

[Apache 2.0](https://github.com/duongnhatthang/meta-bandit/blob/main/LICENSE)

## Note

The code is referencing this [repo](https://github.com/oh-lab/LinearBandit/tree/main).

## BRESS paper experiments

The PCA update clips inputs above unit norm and preserves the magnitude of inputs
below unit norm. The previous update normalized every nonzero input to unit norm.
A regression test covers zero, subunit, and above-unit inputs:

```sh
python -m pip install pytest
python -m pytest -q
```

The saved paired runs in `experiments/bress2026/results` contain five trials for
each of the delayed-reveal and early-reveal settings, with both the previous and
corrected PCA updates. Each trial has 6,000 tasks and 2,000 rounds per task.
The previous implementation is preserved in `experiments/bress2026/legacy` only
for this comparison. The notebook uses the corrected implementation.

To regenerate the six manuscript panels from the saved runs and baseline caches:

```sh
python plot_rerun.py cache_data --smooth-errors
```

The figures are written to `experiments/bress2026/figures/imgs_neurips25`.
Cumulative regret is unsmoothed. Error curves and band boundaries use a centered
101-task moving average, truncated at the reveal boundaries and sequence ends.
The bands show the mean plus or minus one pointwise standard deviation over five
trials. The regret panels include PEGE and PEGE-oracle; all panels include BRESS,
SeqRepL, and BOSS.

To rerun the paired experiments, set the worker count for your available capacity:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python rerun.py --workers 8
```

For a quick command-line smoke run with separate outputs:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python rerun.py \
  --workers 4 --trials 1 --tasks 12 --horizon 40 --out /tmp/bress-smoke-results
```
