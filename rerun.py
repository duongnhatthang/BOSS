"""Rerun both notebook environments with paired old and corrected BRESS updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib.util
import logging
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.stats import ortho_group

from evaluation import MODE_ADVERSARY, MODE_ADV_TASK_DIVERSITY, gen_params
import model
from warmuth_algorithms import UncenteredOnlinePCA


ROOT = Path(__file__).resolve().parent / 'experiments' / 'bress2026'


def config(regime, count, horizon):
    squares = [i * i for i in range(int(np.sqrt(count - 1)) + 1)]
    adversarial = regime == 'no_div'
    return dict(
        T=horizon, n_task=count, d=10, m=3, noise_std=1, unit_ball_action=True,
        adv_exr_const=0.1, adv_exr_task=[0, 500, 1000] if adversarial else None,
        SeqRepL_exr_list=squares if adversarial else None,
        mode=MODE_ADVERSARY if adversarial else MODE_ADV_TASK_DIVERSITY,
        p_decay_rate=0, OnlinePCA_exr_const=1.5, OnlinePCA_tau1_const=1,
        OnlinePCA_tau2_const=1, OnlinePCA_stop_exr=count,
        fixed_params=(min(1, 5 * len(squares) / count) if adversarial else 0.15,
                      min(1000, horizon), min(300, horizon)),
    )


def load_legacy_pca():
    spec = importlib.util.spec_from_file_location('legacy_warmuth', ROOT / 'legacy/warmuth_algorithms.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UncenteredOnlinePCA


def run(job, count, horizon, output):
    regime, trial, variant = job
    path = output / f'{regime}-{trial}-{variant}.npz'
    start = time.monotonic()
    args = config(regime, count, horizon)
    seed = 20261116 + trial + (1000 if regime == 'no_div' else 0)
    np.random.seed(seed)
    basis = ortho_group.rvs(dim=args['d'])[:, :args['m']]
    tasks = []
    revealed = 0
    for index in range(count):
        theta, revealed, active_basis = gen_params(basis, args, index, revealed)
        tasks.append((theta, active_basis))

    reward_rng = np.random.default_rng(seed + 10_000)
    np.random.seed(seed + 20_000)
    pca_class = UncenteredOnlinePCA if variant == 'clipped' else load_legacy_pca()

    def seeded_pca(**kwargs):
        kwargs['seed'] = seed + 30_000
        return pca_class(**kwargs)

    model.UncenteredOnlinePCA = seeded_pca
    logging.getLogger().setLevel(logging.ERROR)
    warnings.filterwarnings('ignore', message='UncenteredOnlinePCA.update: W_new trace')
    learner = model.BRESS(args)
    regret = np.zeros(count)
    b_error = np.zeros(count)
    theta_error = np.zeros(count)
    for index, (theta, active_basis) in enumerate(tasks):
        noise = reward_rng.normal(0, args['noise_std'], size=horizon)
        optimal_reward = np.linalg.norm(theta)
        # Run the exploration and the exploratory boundary step using the
        # notebook's action/update methods. After that, greedy actions and the
        # estimate are constant until reset, so sum the remaining regret once.
        exploration_steps = min(horizon, int(learner.base_model.tau_1) + 1)
        cumulative = 0.0
        for error in noise[:exploration_steps]:
            action = learner.select_ctx_unit_ball_action_set()
            mean = np.dot(action, theta)
            learner.update(mean + error)
            cumulative += optimal_reward - mean
        if exploration_steps < horizon:
            action = learner.select_ctx_unit_ball_action_set()
            cumulative += (horizon - exploration_steps) * (optimal_reward - np.dot(action, theta))
        regret[index] = cumulative
        theta_error[index] = np.linalg.norm(learner.theta_hat - theta)
        learner.reset()
        # The notebook reports the subspace sampled after processing this task.
        estimated_basis = learner.B_hat
        b_error[index] = np.linalg.norm(active_basis - estimated_basis @ (estimated_basis.T @ active_basis))
        if (index + 1) % 500 == 0 or index + 1 == count:
            print(f'{regime} trial={trial} {variant} {index + 1}/{count} elapsed={time.monotonic()-start:.1f}s', flush=True)

    assert np.isfinite([regret, b_error, theta_error]).all()
    np.savez(path, regret=np.cumsum(regret), b_error=b_error, theta_error=theta_error,
             p=args['fixed_params'][0], horizon=horizon, eta=learner.online_pca.eta, seed=seed)
    return path.name


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--tasks', type=int, default=6000)
    parser.add_argument('--horizon', type=int, default=2000)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(regime, trial, variant) for trial in range(args.trials)
            for variant in ('clipped', 'legacy') for regime in ('no_div', 'div')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(partial(run, count=args.tasks, horizon=args.horizon, output=args.out), jobs):
            print(f'Saved {name}', flush=True)
