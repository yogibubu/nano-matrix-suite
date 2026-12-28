"""Align existing indole VG curves to electronic references; no QM or dynamics."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    electronic = json.loads((args.output/'electronic_sources.json').read_text())
    controls = json.loads((args.source/'harmonic_controls.json').read_text())
    assert electronic['source_fchk_sha256'] == {
        k: controls['sources'][k] for k in ('S0', 'Lb', 'La')}
    cm_per_hartree = 219474.6313632
    ev_per_hartree = 27.211386245981
    cm_per_ev = cm_per_hartree/ev_per_hartree
    tda = electronic['tda_energies_hartree']
    mc = electronic['mc_energies_hartree']
    brand = {'Lb': 37210., 'La': 40179.}
    curves = {}; origins = {}; hashes = {}
    for root, state in enumerate(('Lb', 'La'), 2):
        file = args.source/(state+'_VG_full42.csv')
        hashes[state] = hashlib.sha256(file.read_bytes()).hexdigest()
        xy = np.loadtxt(file, delimiter=',', skiprows=1)
        vertical = (tda[state]-tda['S0'])*ev_per_hartree
        origin = controls['models'][state+'_VG_full42']['origin_cm']/cm_per_ev
        correction = origin-vertical
        mc_vertical = (mc[str(root)]-mc['1'])*ev_per_hartree
        origins[state] = dict(tda_origin_ev=origin, mc_origin_ev=mc_vertical+correction,
            dft_mrci_origin_ev=brand[state]/cm_per_ev+correction,
            tda_vibronic_correction_ev=correction,
            tda_vertical_ev=vertical, mc_vertical_ev=mc_vertical,
            dft_mrci_vertical_cm=brand[state])
        for method, shift in [('TDA', 0.), ('MC', mc_vertical-vertical)]:
            # Retain the dipole-strength density and the physical photon-energy factor.
            energy = xy[:, 0]/cm_per_ev+shift
            curves[method, state] = (energy, xy[:, 1]*cm_per_ev*energy)
        model = controls['models'][state+'_VG_full42']
        assert model['relative_integrated_strength_error'] < 1e-6
        assert model['spectrum_diagnostics']['time_window_converged']
    grid = np.linspace(4.15, 5.65, 6001)
    total = {m: sum(np.interp(grid, *curves[m, s]) for s in ('Lb', 'La'))
             for m in ('TDA', 'MC')}
    scale = max(float(v.max()) for v in total.values())
    experiment_lb = 35231.4/cm_per_ev
    experiment_la_bound = 36231.4/cm_per_ev
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), sharey=True)
    colors = {'Lb': '#2468a2', 'La': '#cc6930'}
    for ax, method, label in zip(axes, ('TDA', 'MC'), ('TDA/TDA', 'MC/TDA')):
        ax.plot(grid, total[method]/scale, color='#24282c', lw=1.1, label='Total')
        for state, symbol in [('Lb', 'b'), ('La', 'a')]:
            x, y = curves[method, state]
            ax.plot(x, y/scale, color=colors[state], lw=.9, label=r'$L_'+symbol+'$')
            key = 'tda_origin_ev' if method == 'TDA' else 'mc_origin_ev'
            ax.axvline(origins[state][key], color=colors[state], lw=.8, ls=':', alpha=.8)
        ax.axvline(experiment_lb, color='#777777', lw=.8, ls='--')
        ax.set(xlim=(4.15, 5.65), ylim=(-.015, 1.09), xlabel='Photon energy / eV', title=label)
        ax.legend(frameon=False, loc='upper right', fontsize=8)
    axes[0].set_ylabel('Absorption / common relative scale')
    fig.tight_layout(pad=.7, w_pad=1.2)
    for suffix in ('pdf', 'png'):
        fig.savefig(args.output/('indole_300K_uncoupled_VG.'+suffix), dpi=220)
    plt.close(fig)
    report = dict(temperature_K=300, gaussian_sigma_cm=50, modes=42,
        vibronic_model='harmonic Franck-Condon vertical gradient',
        nonadiabatic_couplings=False, DVR=False,
        electronic_sources=electronic, origins=origins, curve_sha256=hashes,
        experimental_Lb_origin_cm=35231.4, experimental_La_origin_lower_bound_cm=36231.4,
        experimental_Lb_origin_ev=experiment_lb,
        experimental_La_origin_lower_bound_ev=experiment_la_bound,
        experimental_source_DOI='10.1039/C001778G',
        DFT_MRCI_source_DOI='10.1039/C001776K',
        DFT_MRCI_geometry='published CC2/cc-pVTZ geometry; transferred TDA correction',
        intensity_scale='one common multiplier; photon energy times the unchanged TDA dipole-strength density',
        photon_energy_factor_included=True)
    (args.output/'band_origins.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
        r'State & TDA & PBE-MC & DFT/MRCI & Experiment\\', r'\midrule']
    for state, symbol in [('Lb', 'b'), ('La', 'a')]:
        d = origins[state]
        expt = f'{experiment_lb:.2f}' if state == 'Lb' else f'$>{experiment_la_bound:.2f}$'
        lines.append(f'$L_{symbol}$ & {d["tda_origin_ev"]:.2f} & {d["mc_origin_ev"]:.2f} & '
                     f'{d["dft_mrci_origin_ev"]:.2f} & {expt}'+r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (args.output/'band_origins.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps(origins, indent=2))


if __name__ == '__main__':
    main()
