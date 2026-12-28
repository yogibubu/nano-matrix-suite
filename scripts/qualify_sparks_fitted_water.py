#!/usr/bin/env python3
"""Bounded water fitted/exact Hartree matrix and probe-amplitude comparison."""
import argparse
import json
import socket
from pathlib import Path
from _sparks_cli import add_sparks_source
add_sparks_source()
import numpy as np
from pyscf import df
from matrix_apoc import electronic_state_from_gaussian_fchk
from matrix_sparks.continuum import (
    AODensityGradient,AOHartreePotential,AODensityFittedHartreePotential,LB94Potential,
    NuclearPotential,ProjectedLocalPotential,RealSphericalChannels,RadialBasis,
    assemble_sparse_radial,SparseResolventBackend,coulomb_boundary,
)


def run(path):
    state=electronic_state_from_gaussian_fchk(path)
    channels=RealSphericalChannels([(l,m) for l in range(4) for m in range(-l,l+1)])
    edges=np.unique(np.r_[np.linspace(0,20,81),np.linalg.norm(state.coordinates_bohr,axis=1)])
    radial=RadialBasis(edges,degree=7,quadrature=12)
    exact=AOHartreePotential(state)
    exact_v=ProjectedLocalPotential(channels,exact)(radial.nodes)
    fixed=(NuclearPotential(channels,state.atomic_numbers,state.coordinates_bohr)(radial.nodes)
           +ProjectedLocalPotential(channels,LB94Potential(AODensityGradient(state)))(radial.nodes))
    def source(r):
        values=np.zeros((len(r),len(channels.labels),3))
        for axis,label in enumerate([(1,1),(1,-1),(1,0)]):
            values[:,channels.labels.tolist().index(list(label)),axis]=r*r*np.exp(-r)
        return values
    def operators(v):
        return assemble_sparse_radial(edges,channels.angular_momenta,lambda r:fixed+v,
                                      degree=7,quadrature=12,source=source)
    def amplitudes(op):
        solver=SparseResolventBackend(op.hamiltonian,op.overlap,op.boundary,op.sources)
        return np.array([solver.evaluate(e,coulomb_boundary(e,20,channels.angular_momenta,1)).amplitudes
                         for e in [.05,.1,.2,.5,1.]])
    reference=operators(exact_v)
    target=amplitudes(reference)
    candidates=[('etb_beta1.5',df.addons.aug_etb(exact.molecule,beta=1.5),1e-10)]
    aux=df.addons.aug_etb(exact.molecule,beta=1.3)
    candidates += [('etb_beta1.3',aux,t) for t in [1e-8,1e-10,1e-12]]
    rows=[]
    for label,basis,tol in candidates:
        try:
            fit=AODensityFittedHartreePotential(state,basis,cholesky_tolerance=tol)
            sampled=ProjectedLocalPotential(channels,fit)(radial.nodes)
            op=operators(sampled)
            delta=op.hamiltonian-reference.hamiltonian
            values=amplitudes(op)
            row=dict(label=label,cholesky_tolerance=tol,diagnostics=fit.diagnostics,
                     h_max_abs=float(abs(delta.data).max()) if delta.nnz else 0.,
                     probe_amplitudes_relative_norm=float(np.linalg.norm(values-target)/np.linalg.norm(target)),
                     probe_amplitudes_relative_norm_by_energy=[float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a,b in zip(values,target)],
                     completed=True)
        except np.linalg.LinAlgError as error:
            row=dict(label=label,cholesky_tolerance=tol,completed=False,reason=str(error))
        rows.append(row)
        print(json.dumps(row),flush=True)
    return dict(host=socket.getfqdn(),results=rows,source='analytic probe, not a molecular Dyson',
                fcht_status='not computed',density_renormalized=False,
                physical_spectrum_acceptance='pending actual Dyson/continuum convergence')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not any(h in socket.getfqdn().lower() for h in ['oracle','mac.homenet']):
        raise SystemExit('Run qualification on Oracle or MAC-STUDIO')
    a.output.write_text(json.dumps(run(a.input),indent=2)+'\n')
