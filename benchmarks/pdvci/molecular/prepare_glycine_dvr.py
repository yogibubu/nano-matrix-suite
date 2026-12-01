"""Save TRINITY's existing glycine torsion/bath Hamiltonian and property integrals.

No QM, new symmetry determination, or reimplementation of the kinetic operator.
The diagnostic trace captures the Galerkin matrices constructed by TRINITY.
"""
import bootstrap  # noqa: F401
import json
from pathlib import Path
import sys
import numpy as np
from benchmarks.trinity_esalci_glycine_d3bj import torsion_one_bath_constrained as source
from matrix_trinity import torsional_bath

HERE=Path(__file__).resolve().parent

class Captured(Exception):
    pass


def capture(potential,metric,**kwargs):
    # First existing scan evaluation is the 32-point grid. Capture the same
    # finite reference used by the established two-coordinate driver.
    saved={}
    def trace(frame,event,arg):
        if frame.f_code is torsional_bath.solve_torsion_one_bath.__code__ and event=='return':
            for key in ('hamiltonian','overlap','amplitude','weight'):
                saved[key]=np.array(frame.f_locals[key],copy=True)
    previous=sys.getprofile()
    try:
        sys.setprofile(trace)
        result=torsional_bath.solve_torsion_one_bath(potential,metric,**kwargs)
    finally:
        sys.setprofile(previous)
    amplitude=saved.pop('amplitude');weight=saved.pop('weight')
    saved['properties']=np.stack([amplitude.conj().T@((weight*kwargs['dipole_au'][...,a].ravel())[:,None]*amplitude) for a in range(3)])
    np.savez_compressed(HERE/'glycine_dvr_galerkin.npz',**saved,potential_cm=potential,
        metric_covariant=metric,dipole_au=kwargs['dipole_au'],
        reference_energies_cm=result.energies_cm,reference_ground_moments_au=result.transition_dipoles_au)
    (HERE/'glycine_dvr_preparation.json').write_text(json.dumps(dict(
        source='benchmarks/trinity_esalci_glycine_d3bj/torsion_one_bath_constrained.py',
        method='B3LYP-D3BJ/6-31G*',new_qm_points=0,torsion_grid=len(potential),
        bath_occupations=kwargs['occupation_count'],quadrature=kwargs['quadrature_count'],
        bath_frequency_cm=kwargs['oscillator_frequency_cm'],
        model='full sampled 2D Laplace-Beltrami metric, constrained transverse bath and remaining 22-mode local ZPE'),indent=2)+'\n')
    raise Captured

if __name__=='__main__':
    source.solve_torsion_one_bath=capture
    try:source.run(occupations=(6,))
    except Captured:print((HERE/'glycine_dvr_preparation.json').read_text())
