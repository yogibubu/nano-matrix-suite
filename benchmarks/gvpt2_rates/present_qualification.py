"""Render an existing energy/rate/REWL qualification without refitting it."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--figure', type=Path, required=True)
    args = p.parse_args()
    d = np.load(args.directory/'predictions.npz')
    sampling = json.loads((args.directory/'sampling_report.json').read_text())['rows']
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.6), constrained_layout=True)
    train, held = ~d['held_out_states'], d['held_out_states']
    error = d['predicted_energies']-d['reference_energies']
    ax = axes[0, 0]
    ax.scatter(d['reference_energies'][train], error[train], s=10, c='#9da9b6', label='Calibration')
    ax.scatter(d['reference_energies'][held], error[held], s=20, c='#c86c24', marker='x', label='Held out')
    ax.axhline(0, color='black', lw=.7)
    ax.set(xlabel=r'GVPT2 energy / cm$^{-1}$', ylabel=r'Energy residual / cm$^{-1}$', title='(a) Predictive energy error')
    ax.legend(fontsize=7, frameon=False)
    ax = axes[0, 1]
    held = d['held_out_pairs']
    for select, color, name in ((~held, '#9da9b6', 'Calibration'), (held, '#c86c24', 'Held out')):
        ax.scatter(d['reference_rates'][select], d['predicted_rates'][select], s=10, c=color, alpha=.8, label=name)
    limits = [1e-5, 2e3]
    ax.plot(limits, limits, 'k-', lw=.8)
    ax.set(xscale='log', yscale='log', xlim=limits, ylim=limits,
           xlabel=r'GVPT2 $A$ / s$^{-1}$', ylabel=r'Algebraic $A$ / s$^{-1}$', title='(b) State-to-state emission rates')
    ax = axes[1, 0]
    temperatures = [r['temperature_K'] for r in sampling]
    ax.errorbar(temperatures, [100*r['partition_relative_error'] for r in sampling],
        yerr=[100*r['partition_relative_standard_error'] for r in sampling],
        marker='o', color='#246a8c', capsize=3, label='WL / exact algebraic model')
    ax.plot(temperatures, [100*r['model_vs_gvpt2_partition_relative_error'] for r in sampling],
        's--', color='#c86c24', label='Algebraic model / GVPT2')
    ax.axhline(0, color='black', lw=.7)
    ax.set(xlabel='Temperature / K', ylabel='Partition-sum difference / %', title='(c) Finite-domain thermal sums')
    ax.legend(fontsize=6.7, frameon=False)
    ax = axes[1, 1]
    for key, style, name in (
        ('exact_gvpt2_mean_subset_rate_s_inverse', 's--', 'Direct GVPT2'),
        ('exact_model_mean_subset_rate_s_inverse', 'o-', 'Exact algebraic model'),
        ('sampled_mean_subset_rate_s_inverse', 'x:', 'Wang-Landau')):
        ax.plot(temperatures, [r[key] for r in sampling], style, label=name)
    ax.set(xlabel='Temperature / K', ylabel=r'Mean selected-channel rate / s$^{-1}$', title='(d) Thermal emission-rate averages')
    ax.legend(fontsize=7, frameon=False)
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.title.set_size(9)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure)
    fig.savefig(args.figure.with_suffix('.png'), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
