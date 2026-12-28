"""Plot the archived, verified acquisition-order comparisons."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    a = p.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, name, title in zip(axes, ('benzonitrile', 'naphthalene'),
                               ('Benzonitrile: 637-column pool', 'Naphthalene: 804-column pool')):
        d = json.loads((a.root/name/'report.json').read_text())
        assert (a.root/name/'independent_verification.json').exists()
        for i in range(32):
            curve = d['curves'][f'random_{i:02d}']
            ax.plot([x['columns'] for x in curve], [max(x['q']) for x in curve],
                    lw=.6, color='0.7', alpha=.6)
        for key, label, color in [('frontier', 'Frontier weight', '#1565a7'),
                                  ('energy_window', 'Energy windows', '#bc601b')]:
            curve = d['curves'][key]
            ax.plot([x['columns'] for x in curve], [max(x['q']) for x in curve],
                    lw=1.8, label=label, color=color)
        ax.plot([], [], color='0.7', label='Random tails (32)')
        ax.axhline(.01, color='black', ls=':', lw=1)
        ax.set_yscale('log')
        ax.set_xlabel('Complete columns acquired')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Larger first-hit residual (M+E, M)')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.root/'aromatic_order_baselines.pdf')
    fig.savefig(a.root/'aromatic_order_baselines.png', dpi=180)


if __name__ == '__main__':
    main()
