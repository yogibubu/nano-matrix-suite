#!/usr/bin/env python3
"""Verify Coulomb fitting algebra and measure its explicit approximation error."""
import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source
add_sparks_source()
import numpy as np
from pyscf import df,gto
from matrix_apoc import electronic_state_from_gaussian_fchk
from matrix_apoc.state import ElectronicState,gaussian_basis_from_pyscf
from matrix_sparks.continuum import AOHartreePotential,AODensityFittedHartreePotential


def points_for(state,count):
    directions=np.random.default_rng(261026).normal(size=(count,3))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    return (state.coordinates_bohr[np.arange(count)%len(state.atomic_numbers)]
            + directions*np.geomspace(.1,20,count)[:,None])


def exact_gaussian():
    errors=[]
    for cart in [False,True]:
        mol=gto.M(atom='He 0 0 0',basis={'He':[[0,[.7,1.0]]]},cart=cart,verbose=0)
        state=ElectronicState(
            atomic_numbers=mol.atom_charges(),coordinates_bohr=mol.atom_coords(),
            overlap_ao=mol.intor('int1e_ovlp'),mo_coefficients=(np.ones((1,1)),),
            mo_occupations=(np.array([2.]),),basis=gaussian_basis_from_pyscf(mol),
        )
        p=np.r_[np.zeros((1,3)),points_for(state,64)]
        reference=AOHartreePotential(state)(p)
        fit=AODensityFittedHartreePotential(state,{'He':[[0,[1.4,1.0]]]},cholesky_tolerance=1e-12)
        errors.append(float(abs(fit(p)-reference).max()))
    if max(errors)>1e-12:
        raise AssertionError('Exactly representable Gaussian density fit failed')
    return errors


def run(paths):
    report=dict(host=socket.getfqdn(),exact_gaussian_max_abs=exact_gaussian(),
                molecular_comparisons=[],fit_is_default=False)
    for path in paths:
        state=electronic_state_from_gaussian_fchk(path)
        reference=AOHartreePotential(state)
        points=points_for(state,512)
        direct=reference(points)
        # Fixed alternatives, not an optimization against the evaluation points.
        candidates=[('universal_jfit','def2-universal-jfit',1e-10),
                    ('etb_beta1.5',df.addons.aug_etb(reference.molecule,beta=1.5),1e-10)]
        if len(state.atomic_numbers)==3:
            candidates.append(('etb_beta1.3',df.addons.aug_etb(reference.molecule,beta=1.3),1e-10))
        for label,aux,tolerance in candidates:
            tick=perf_counter()
            fit=AODensityFittedHartreePotential(state,aux,cholesky_tolerance=tolerance)
            preparation=perf_counter()-tick
            fitted=fit(points)
            full=points_for(state,118080)
            tick=perf_counter(); sampled=fit(full); grid_seconds=perf_counter()-tick
            error=abs(fitted-direct)
            row=dict(file=path.name,label=label,basis_functions=len(state.overlap_ao),
                     preparation_seconds=preparation,grid_points=len(full),grid_seconds=grid_seconds,
                     max_abs_potential_error=float(error.max()),rms_potential_error=float(np.sqrt(np.mean(error**2))),
                     finite_grid=bool(np.all(np.isfinite(sampled))),diagnostics=fit.diagnostics,
                     accuracy_accepted_for_spectra=False)
            report['molecular_comparisons'].append(row)
            print(json.dumps(row),flush=True)
            if abs(fit.diagnostics['charge_constraint_error'])>1e-9 or not row['finite_grid']:
                raise ArithmeticError('Charge/finite-field qualification failed')
    report['implementation_checks_passed']=True
    report['molecular_accuracy_status']='Potential errors measured; Hamiltonian/spectrum acceptance pending'
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not any(host in socket.getfqdn().lower() for host in ['oracle','mac.homenet']):
        raise SystemExit('Run numerical qualification on Oracle or MAC-STUDIO')
    result=run(args.inputs)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
