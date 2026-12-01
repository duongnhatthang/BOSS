"""Render the six manuscript panels and a paired PCA comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parent / 'experiments' / 'bress2026'
METRICS = (
    ('reg', 'regret', 'RegExp', 'Cumulative regret'),
    ('B', 'b_error', 'B', 'Subspace error'),
    ('theta', 'theta_error', 'theta', 'Task parameter error'),
)
BASELINES = (
    ('SeqRepL', 'SeqRepL', '#b15926'),
    ('BOSS', 'PMA_no_oracle', '#00876b'),
)
REGRET_ONLY_BASELINES = (
    ('PEGE', 'PEGE', '#7851a9'),
    ('PEGE-oracle', 'PEGE_oracle', '#656d78'),
)
REGIMES = (('no_div', 'Delayed and restricted dimensions', 'NoTaskDiv'),
           ('div', 'Dimensions revealed in the first three tasks', 'TaskDiv'))
REVEAL_CUTS = {'no_div': (500, 1000), 'div': (1, 2)}
SMOOTHING_WINDOW = 101


def smooth_by_phase(values, cuts):
    """Average a centered task window without crossing a reveal boundary."""
    radius = SMOOTHING_WINDOW // 2
    smoothed = []
    for phase in np.split(values, cuts):
        index = np.arange(len(phase))
        left = np.maximum(0, index - radius)
        right = np.minimum(len(phase), index + radius + 1)
        sums = np.concatenate(([0.0], np.cumsum(phase)))
        smoothed.append((sums[right] - sums[left]) / (right - left))
    return np.concatenate(smoothed)


def plot_line(ax, mean, std, label, color, width=1.5, smoothing_cuts=None):
    if smoothing_cuts is not None:
        mean = smooth_by_phase(mean, smoothing_cuts)
        std = smooth_by_phase(std, smoothing_cuts)
    x = np.arange(1, len(mean) + 1)
    ax.plot(x, mean, lw=width, label=label, color=color)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.10, linewidth=0)


def setup_axis(ax, label):
    ax.set(xlim=(1, 6000), xlabel='Task', ylabel=label)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.18)
    ax.spines[['top', 'right']].set_visible(False)
    if label == 'Cumulative regret':
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: '%gM' % (y / 1e6) if y else '0'))


def load_trials(regime, key, variant):
    result = []
    for trial in range(5):
        with np.load(ROOT / 'results' / f'{regime}-{trial}-{variant}.npz') as data:
            assert data[key].shape == (6000,) and data['horizon'] == 2000
            assert np.isfinite(data[key]).all()
            result.append(data[key])
    return np.stack(result)


def render(cache_path, figure_path, smooth_errors):
    plt.rcParams.update({'font.size': 10, 'axes.labelcolor': '#222b3b', 'axes.titleweight': 'semibold'})
    manuscript_path = figure_path / 'imgs_neurips25'
    manuscript_path.mkdir(parents=True, exist_ok=True)
    overview, axes = plt.subplots(2, 3, figsize=(13.2, 7.3), constrained_layout=True)
    for row, (regime, regime_label, cache_prefix) in enumerate(REGIMES):
        for col, (suffix, key, cache_metric, label) in enumerate(METRICS):
            cuts = REVEAL_CUTS[regime] if smooth_errors and key != 'regret' else None
            fixed = load_trials(regime, key, 'clipped')
            old = load_trials(regime, key, 'legacy')
            ax = axes[row, col]
            plot_line(ax, old.mean(axis=0), old.std(axis=0), 'Previous normalization', '#76818f',
                      smoothing_cuts=cuts)
            plot_line(ax, fixed.mean(axis=0), fixed.std(axis=0), 'Unit-ball clipping', '#165cb2', 1.8,
                      smoothing_cuts=cuts)
            setup_axis(ax, label)
            if col == 0:
                ax.set_title(regime_label, loc='left', fontsize=10)
            if row == col == 0:
                ax.legend(loc='upper left', frameon=False, fontsize=8)

            fig, ax = plt.subplots(figsize=(4.1, 3), constrained_layout=True)
            cached = np.load(cache_path / f'{cache_prefix}_{cache_metric}2.npy', allow_pickle=True).item()
            plot_line(ax, fixed.mean(axis=0), fixed.std(axis=0), 'BRESS', '#165cb2', 1.65,
                      smoothing_cuts=cuts)
            baselines = BASELINES + REGRET_ONLY_BASELINES if key == 'regret' else BASELINES
            for display, cache_key, color in baselines:
                mean, std = cached[f'mean_{cache_key}2'], cached[f'std_{cache_key}2']
                assert mean.shape == std.shape == (6000,) and np.isfinite([mean, std]).all()
                plot_line(ax, mean, std, display, color, 1.15, smoothing_cuts=cuts)
            setup_axis(ax, label)
            # Panels are reduced to about 2.1 inches wide in the manuscript.
            ax.set_xlabel('Task', fontsize=16)
            panel_label = 'Task parameter\nerror' if key == 'theta_error' else label
            ax.set_ylabel(panel_label, fontsize=16)
            ax.tick_params(axis='both', labelsize=14)
            ax.xaxis.set_major_locator(MultipleLocator(2000))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if key == 'regret':
                ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
            legend_position = ({'loc': 'center right', 'bbox_to_anchor': (1, 0.68)}
                               if regime == 'no_div' and key == 'theta_error'
                               else {'loc': 'best'})
            ax.legend(**legend_position, frameon=False, fontsize=12, ncol=2,
                      handlelength=1.5, handletextpad=0.5, columnspacing=0.9)
            fig.savefig(manuscript_path / f'{regime}_{suffix}.png', dpi=300)
            fig.savefig(manuscript_path / f'{regime}_{suffix}.pdf')
            plt.close(fig)
            if key == 'regret':
                print(regime, 'old', old[:, -1].mean(), 'fixed', fixed[:, -1].mean(),
                      'paired changes', (fixed - old)[:, -1])
    overview.suptitle('BRESS with corrected PCA input clipping', fontsize=16, fontweight='bold')
    overview.savefig(figure_path / 'normalization-rerun.png', dpi=170)
    plt.close(overview)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache_path', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'figures')
    parser.add_argument('--smooth-errors', action='store_true')
    args = parser.parse_args()
    render(args.cache_path, args.output_dir, args.smooth_errors)
