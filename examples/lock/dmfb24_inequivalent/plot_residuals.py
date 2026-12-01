#!/usr/bin/env python3
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
rows = list(csv.DictReader((HERE / 'source' / 'dmfb24_885_lines.csv').open()))
x = np.arange(1, len(rows) + 1)
xiam = np.asarray([float(row['XIAM_obs_minus_calc_kHz']) for row in rows])
belgi = np.asarray([float(row['BELGI_obs_minus_calc_kHz']) for row in rows])
fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, constrained_layout=True)
axes[0].scatter(x, xiam, s=5, color='#8b3a3a', alpha=.7, rasterized=True)
axes[0].axhline(0, color='black', lw=.6); axes[0].set_ylabel('XIAM O-C / kHz')
axes[0].text(.99,.92, 'RMS = 544.1 kHz (rounded table)', ha='right', va='top', transform=axes[0].transAxes)
axes[1].scatter(x, belgi, s=5, color='#245b8a', alpha=.75, rasterized=True)
axes[1].axhline(0, color='black', lw=.6); axes[1].set_ylabel('BELGI O-C / kHz'); axes[1].set_xlabel('Published transition index')
axes[1].text(.99,.92, 'RMS = 4.557 kHz (rounded table)', ha='right', va='top', transform=axes[1].transAxes)
out = ROOT / 'docs' / 'papers' / 'lock_jcp' / 'figures' / 'dmfb24_cross_program_residuals'
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix('.pdf'))
fig.savefig(out.with_suffix('.png'), dpi=240)
