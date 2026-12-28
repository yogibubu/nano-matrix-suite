"""Verify and compare the six completed indole harmonic surfaces."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

EV = 27.211386245981
BOHR_ANGSTROM = .529177210903
LABELS = ['S0', 'Lb', 'La']


def match_modes(first, second, masses, rotation):
    """One-to-one mass-metric overlap assignment after value-only alignment.

    Cartesian mode vectors have native PySCF normalization sum(m_i u_i^2)=1.
    Only the geometry-dependent rigid rotation is applied; eigenvector phases
    never enter a frequency difference.
    """
    moved = np.asarray(second)@rotation
    overlap = np.einsum('a,iar,jar->ij', masses, first, moved)
    rows, columns = linear_sum_assignment(-abs(overlap)**2)
    if not np.array_equal(rows, np.arange(len(first))):
        raise ValueError('Incomplete normal-mode correspondence.')
    return columns, overlap


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('h20_root', type=Path)
    p.add_argument('mc_root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    from pyscf import lib
    from pyscf.hessian import thermo
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    mol = lib.chkfile.load_mol(str(a.reference/'rhf.chk'))
    masses = mol.atom_mass_list(isotope_avg=True)
    xyz0 = mol.atom_coords()*BOHR_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    # Define a common bond list from the original geometry, not an optimized
    # model-dependent connectivity. For indole it must contain 17 bonds.
    bonds = [(i, j) for i in range(mol.natm) for j in range(i)
             if np.linalg.norm(xyz0[i]-xyz0[j]) <
                 (1.25 if 'H' in (symbols[i], symbols[j]) else 1.7)]
    if len(bonds) != 17:
        raise ValueError('Original indole connectivity is inconsistent.')
    records = {}; verified = {}; source_fingerprints = {}
    for kind, root in [('H20', a.h20_root), ('MC', a.mc_root)]:
        records[kind] = {}; verified[kind] = {}
        for state in LABELS:
            folder = root/f'{kind}_{state}'
            record = json.loads((folder/'result.json').read_text())
            if record['status'] != 'PASS' or record['request']['state'] != state:
                raise ValueError('Incomplete or mismatched surface.')
            xyz = np.asarray(record['optimized']['coordinates_bohr'])
            gradient = np.asarray(record['optimized']['gradient'])
            if abs(gradient).max() > record['request']['geometric']['convergence_gmax']:
                raise ValueError('A surface fails its stationary-point criterion.')
            hess = np.load(folder/'hessian.npz')['hessian']
            matrix = hess.transpose(0, 2, 1, 3).reshape(xyz.size, xyz.size)
            antisymmetry = float(abs(matrix-matrix.T).max())
            if antisymmetry > record['request']['Hessian_antisymmetry_limit']:
                raise ValueError('A saved Hessian fails the symmetry criterion.')
            current = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            analysis = thermo.harmonic_analysis(current, hess, mass=masses)
            f = np.asarray(record['frequencies_cm_1_real'])+1j*np.asarray(record['frequencies_cm_1_imag'])
            np.testing.assert_allclose(analysis['freq_wavenumber'], f, atol=1e-6, rtol=0)
            if len(f) != 42:
                raise ValueError('Indole must have 42 vibrational modes.')
            records[kind][state] = record
            verified[kind][state] = analysis
            source_fingerprints[f'{kind}_{state}'] = dict(result=sha(folder/'result.json'),
                    hessian=sha(folder/'hessian.npz'), actual_Hessian_antisymmetry=antisymmetry)
    summary = {}; frequency_rows = []; bond_rows = []
    for state in LABELS:
        h = records['H20'][state]; m = records['MC'][state]
        hxyz = np.asarray(h['optimized']['coordinates_bohr'])*BOHR_ANGSTROM
        mxyz = np.asarray(m['optimized']['coordinates_bohr'])*BOHR_ANGSTROM
        aligned, rotation = mass_eckart_align(mxyz, hxyz, masses, return_rotation=True)
        order, overlaps = match_modes(verified['H20'][state]['norm_mode'],
                                      verified['MC'][state]['norm_mode'], masses, rotation)
        hf = verified['H20'][state]['freq_wavenumber']
        mf = verified['MC'][state]['freq_wavenumber'][order]
        bond_differences = []
        for i, j in bonds:
            hlength = float(np.linalg.norm(hxyz[i]-hxyz[j]))
            mlength = float(np.linalg.norm(mxyz[i]-mxyz[j]))
            bond_differences.append(mlength-hlength)
            bond_rows.append([state, i, symbols[i], j, symbols[j], hlength, mlength, mlength-hlength])
        for k, partner in enumerate(order):
            frequency_rows.append([state, k, int(partner), float(hf[k].real), float(hf[k].imag),
                                   float(mf[k].real), float(mf[k].imag),
                                   float(mf[k].real-hf[k].real), float(abs(overlaps[k, partner]))])
        imaginary = int(np.sum(abs(hf.imag) > 1)+np.sum(abs(mf.imag) > 1))
        summary[state] = dict(bond_length_MAE_angstrom=float(np.mean(abs(np.array(bond_differences)))),
            maximum_aligned_displacement_angstrom=float(np.linalg.norm(aligned-hxyz, axis=1).max()),
            matched_frequency_MAE_cm_1=float(np.mean(abs(mf.real-hf.real))) if not imaginary else None,
            minimum_matched_mode_overlap=float(min(abs(overlaps[k, j]) for k, j in enumerate(order))),
            total_imaginary_modes=imaginary,
            adiabatic_gap_H20_eV=float((h['optimized']['energy_hartree']-
                records['H20']['S0']['optimized']['energy_hartree'])*EV),
            adiabatic_gap_MC_eV=float((m['optimized']['energy_hartree']-
                records['MC']['S0']['optimized']['energy_hartree'])*EV))
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output/'frequencies.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['state', 'H20_mode_zero_based', 'MC_mode_zero_based', 'H20_real_cm-1',
            'H20_imag_cm-1', 'MC_real_cm-1', 'MC_imag_cm-1', 'MC_minus_H20_cm-1', 'mass_metric_overlap'])
        writer.writerows(frequency_rows)
    with (a.output/'bonds.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['state', 'atom_i_zero_based', 'symbol_i', 'atom_j_zero_based', 'symbol_j',
                          'H20_angstrom', 'MC_angstrom', 'MC_minus_H20_angstrom'])
        writer.writerows(bond_rows)
    report = dict(status='PASS', driver_sha256=sha(__file__), surfaces=source_fingerprints,
                  masses_amu=masses.tolist(), isotopic_convention='PySCF isotope-averaged atomic masses',
                  summary=summary, interpretation='Differences between methods, not errors against experiment')
    (a.output/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = ['| State | Bond-length MAE / Å | Frequency MAE / cm⁻¹ | Minimum mode overlap |',
             '|---|---:|---:|---:|']
    for state, r in summary.items():
        f = f"{r['matched_frequency_MAE_cm_1']:.2f}" if r['matched_frequency_MAE_cm_1'] is not None else 'Imaginary modes present'
        lines.append(f"| {state} | {r['bond_length_MAE_angstrom']:.5f} | {f} | {r['minimum_matched_mode_overlap']:.3f} |")
    (a.output/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('INDOLE_SURFACE_COMPARISON_PASS', summary, flush=True)


if __name__ == '__main__':
    main()
