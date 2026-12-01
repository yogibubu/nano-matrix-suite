#!/usr/bin/env python3
"""Report maximum errors of an uncalibrated spatial-K diagnostic, all controls."""
from pathlib import Path
import json,csv,hashlib,statistics
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/tda_rydberg_diagnosis_20261022'


def main():
    rows=[];cases={};max_reconstruction=0
    for path in sorted(OUT.glob('*/result.json')):
        d=json.loads(path.read_text());system=d['system'];sample=[]
        max_reconstruction=max(max_reconstruction,d['reconstruction_max_error_ev'])
        for target in d['assignments']:
            row=dict(system=system,target=target['metadata_index'],family=target['family'],state=target['state'],tbe_ev=target['tbe_ev'],resolved=target['resolved'])
            if target['resolved']:
                k=target['reference_root']-1;desc=d['descriptors'][k]
                row.update(root=k+1,baseline_ev=d['original_energies_ev'][k],baseline_error_ev=d['original_energies_ev'][k]-target['tbe_ev'],
                    gap_ev=d['gap_ev'][k],coulomb_2j_ev=d['coulomb_2j_ev'][k],exchange_binding_ev=d['original_exchange_binding_ev'][k],
                    hole_variance_bohr2=desc['hole_variance_bohr2'],particle_variance_bohr2=desc['particle_variance_bohr2'],
                    hole_radius_angstrom=desc['hole_variance_bohr2']**.5*.529177210903,
                    particle_radius_angstrom=desc['particle_variance_bohr2']**.5*.529177210903,
                    particle_to_hole_radius_ratio=(desc['particle_variance_bohr2']/desc['hole_variance_bohr2'])**.5)
                for model in ('point','gaussian'):
                    v=d['models'][model];rayleigh=v['fixed_vector_rayleigh_ev'][k]
                    # Explicit posteriori diagnostic: correct only preassigned Rydberg states.
                    energy=rayleigh if target['family']=='rydberg' else row['baseline_ev']
                    row.update({model+'_posterior_ev':energy,model+'_posterior_error_ev':energy-target['tbe_ev'],model+'_fixed_vector_shift_ev':v['first_order_correction_ev'][k]})
                    if v['rediagonalized']:
                        match=next((m for m in v['matched_to_original'] if m['reference_root']==k+1 and m['reliable']),None)
                        row[model+'_full_match']=match
                        if match:
                            e=v['roots_ev'][match['root']-1];row[model+'_full_ev']=e;row[model+'_full_error_ev']=e-target['tbe_ev']
                if target['family']=='rydberg':sample.append(row)
            rows.append(row)
        cases[system]=dict(assigned_rydberg=len(sample),requested_rydberg=sum(a['family']=='rydberg' for a in d['assignments']),
            maximum_absolute_error_ev={name:max((abs(x[name+'_error_ev']) for x in sample),default=None) for name in ('baseline','point_posterior','gaussian_posterior')},
            mae_ev={name:statistics.mean(abs(x[name+'_error_ev']) for x in sample) if sample else None for name in ('baseline','point_posterior','gaussian_posterior')},
            production_default_changed=False,full_rediagonalization=all(v['rediagonalized'] for v in d['models'].values()))
    payload=dict(cases=cases,rows=rows,reconstruction_max_error_ev=max_reconstruction,
        interpretation='Exploratory diagnosis after inspecting these systems. No parameters fitted and no production defaults changed. Point and Gaussian source potentials are one-electron integrals of semiempirical atom-charge models, not backend ERIs. Posteriori corrections use unchanged eigenvectors/intensities and apply only to preassigned Rydberg states. Full re-solves on three aromatic systems show valence shifts and state mixing. Unresolved assignments cannot establish a maximum-error bound for all targets.',
        formula=dict(potential='erf(sqrt(alpha_A)*|r-R_A|)/|r-R_A|',alpha='pi*eta_A^2/2, same resident atomic hardness; pair of identical Gaussian densities has onsite eta_A',exchange='sum_A q_A^ij <a|v_A|b>',posteriori='Delta omega=a_response*<X|(K_original-K_spatial)|X>, only assigned Rydberg states'),
        source_sha256={name:hashlib.sha256((ROOT/'tools/qualification'/name).read_bytes()).hexdigest() for name in ('diagnose_tda_rydberg_extent.py','summarize_tda_rydberg_extent.py')})
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    fields=sorted({k for row in rows for k in row if not k.endswith('_match')})
    with (OUT/'states.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['# Rydberg extent diagnostic','','No production parameter or response Hamiltonian has been changed. The exploratory prototype uses the fixed PBE0/AVTZ references and a_response=.225. No reference energies enter the model potentials. This is diagnosis on inspected systems, not an independent benchmark.','',
           'The original atom-population K has no direct information about the real radial extent of the particle. The diagnostic replaces its virtual atom-population contraction by matrix elements of unit atom-source potentials. Only one-electron integrals are computed; J remains original Ohno and no backend response ERIs are used.','',
           '`v_A(r)=erf(sqrt(alpha_A)*|r-R_A|)/|r-R_A|`, `alpha_A=pi*eta_A^2/2`. The width uses the original resident hardness: two identical Gaussian model charges have onsite interaction eta_A. Point-source potentials are a separate diagnostic control.','',
           'The posteriori variant uses unchanged state vectors and strengths: `Delta omega=a_response*<X|(K_original-K_spatial)|X>`, applied only to states preassigned as Rydberg. Compact assigned valence states have exactly zero posteriori shift. This is an energy correction, not a re-solved response or a vibronic/derivative model.','',
           '| Molecule | Assigned / requested Rydberg | Original max / eV | Point posterior max / eV | Gaussian posterior max / eV |','| --- | ---: | ---: | ---: | ---: |']
    for name,c in cases.items():
        v=c['maximum_absolute_error_ev'];lines.append(f"| {name} | {c['assigned_rydberg']}/{c['requested_rydberg']} | {v['baseline']:.4f} | {v['point_posterior']:.4f} | {v['gaussian_posterior']:.4f} |")
    lines+=['','## Assessment','','The Gaussian posteriori variant strongly reduces the largest aromatic Rydberg errors, but the uracil control worsens to approximately 0.91 eV and several individual states overshoot. This form is not adopted as a universal correction. A pure constant Rydberg shift or a new atom-distance tail is not justified by this test. The spatial diagnostic supports investigating the extent information lost in atom populations, alongside imported orbital energies and state assignments.','',
            'Full re-diagonalizations on pyridine, pyrrole and imidazole are archived separately from fixed-vector Rayleigh corrections. Applying the spatial K to the whole space moves valence states and can change root mixing. The reported maximum-error table uses the same preassigned Rydberg targets, without selecting states by their error.','',
            f'The original energy decomposition (orbital gap + 2J - aK) reconstructs the stored eigenvalues to {max_reconstruction:.3g} eV. This is a numerical implementation check, not a physical accuracy bound.','',
            'Raw one-electron model-potential matrices and eigenvectors are retained on Oracle in `/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/tda_rydberg_diagnosis_20261022/`. Reproduce with `diagnose_tda_rydberg_extent.py --system SYSTEM` and optionally `--solve`, then `summarize_tda_rydberg_extent.py`.','']
    (OUT/'README.md').write_text('\n'.join(lines));print(json.dumps(cases,indent=2))

if __name__=='__main__':main()
