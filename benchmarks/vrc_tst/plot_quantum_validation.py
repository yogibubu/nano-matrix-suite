"""Plot saved validation arrays; no PES, electronic or scattering calculation."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(folder):
    summary = json.loads((folder/'quantum_validation.json').read_text())
    with np.load(folder/'transmission.npz') as data:
        e = data['energies_cm']; selected = e <= 350
        exact = data['exact']; numerical = data['numerical']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    ax = axes[0]
    ax.plot(e[selected], exact[selected], color='#235b87', label='Exact continuum')
    indices = np.flatnonzero(selected)[::8]
    ax.plot(e[indices], numerical[indices], 'o', ms=3, mfc='none', color='#c66231', label='Projected channels')
    ax.axvline(120., color='.45', ls=':', lw=1)
    ax.set(xlabel=r'Energy / cm$^{-1}$', ylabel='Transmission probability', ylim=(-.02, 1.02))
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.text(.96, .07, '(a)', transform=ax.transAxes, ha='right')
    ax = axes[1]
    t = summary['temperatures_K']
    ax.plot(t, summary['exact_quantum_over_classical'], 'o-', color='#235b87', label='Quantum propagation')
    ax.plot(t, summary['wigner_factors_reference_only'], 's--', color='#c66231', label='Wigner comparison')
    ax.set(xlabel='Temperature / K', ylabel='Quantum / classical flux', xscale='log')
    ax.set_xticks(t, [str(int(v)) for v in t])
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.text(.96, .07, '(b)', transform=ax.transAxes, ha='right')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder/'quantum_validation.pdf')
    fig.savefig(folder/'quantum_validation.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    plot(parser.parse_args().folder)
