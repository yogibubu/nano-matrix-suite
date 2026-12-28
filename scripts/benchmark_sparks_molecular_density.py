#!/usr/bin/env python3
"""FCHK data preflight and fixed-density continuum solver benchmark.

No electronic job, molecular Dyson approximation or FCHT spectrum is produced.
Three analytic probe sources test the existing solver contracts only.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source
add_sparks_source()

import numpy as np
from matrix_apoc import electronic_state_from_gaussian_fchk
from matrix_sparks.continuum import (
    AODensityGradient, AOHartreePotential, LB94Potential, NuclearPotential,
    ProjectedLocalPotential, RadialBasis, RealSphericalChannels,
    SpectralRMatrixBackend, SparseResolventBackend, assemble_radial,
    assemble_sparse_radial, coulomb_boundary,
)


def run(initial_path, final_path, lmax):
    states = {}
    provenance = {}
    for name,path in [('initial',initial_path),('final',final_path)]:
        if path is None:
            continue
        states[name] = state = electronic_state_from_gaussian_fchk(path)
        number = sum(float(np.trace(state.density_ao(i) @ state.overlap_ao))
                     for i in range(state.spin_channels))
        provenance[name] = dict(
            file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            charge=state.charge, spin_channels=state.spin_channels,
            basis_functions=len(state.overlap_ao), actual_density_electrons=number,
            expected_electrons=int(sum(state.atomic_numbers)-state.charge),
            density_renormalized=False,
            density_source='APOC authoritative stored post-SCF density, when present',
        )
    state = states['initial']
    channels = RealSphericalChannels([(l, m) for l in range(lmax+1) for m in range(-l,l+1)])
    radii = np.linalg.norm(state.coordinates_bohr,axis=1)
    edges = np.unique(np.r_[np.linspace(0,20,81),radii])
    radial = RadialBasis(edges,degree=7,quadrature=12)
    density = AODensityGradient(state)
    hartree = AOHartreePotential(state)
    xc = LB94Potential(density)
    tick = perf_counter()
    electronic = ProjectedLocalPotential(channels,lambda points: hartree(points)+xc(points))
    nuclear = NuclearPotential(channels,state.atomic_numbers,state.coordinates_bohr)
    sampled = nuclear(radial.nodes)+electronic(radial.nodes)
    potential_seconds = perf_counter()-tick
    def potential(r):
        if not np.array_equal(r,radial.nodes):
            raise ValueError('Benchmark must compare the identical sampled analytic field')
        return sampled
    def sources(r):
        probe=np.zeros((len(r),len(channels.labels),3))
        for axis,label in enumerate([(1,1),(1,-1),(1,0)]):
            index=channels.labels.tolist().index(list(label))
            probe[:,index,axis]=r*r*np.exp(-r)
        return probe
    results=[]
    operators=[]
    solvers=[]
    for name,assembler,backend in [
        ('dense_spectral',assemble_radial,SpectralRMatrixBackend),
        ('sparse_resolvent',assemble_sparse_radial,SparseResolventBackend),
    ]:
        tick=perf_counter()
        op=assembler(edges,channels.angular_momenta,potential,degree=7,quadrature=12,source=sources)
        assembly_seconds=perf_counter()-tick
        tick=perf_counter()
        solver=backend(op.hamiltonian,op.overlap,op.boundary,op.sources)
        prep_seconds=perf_counter()-tick
        energies=np.array([.05,.1,.2,.5,1.])
        amplitudes=[]; scattering=[]
        tick=perf_counter()
        for energy in energies:
            out=solver.evaluate(energy,coulomb_boundary(energy,20,channels.angular_momenta,1))
            amplitudes.append(out.amplitudes); scattering.append(out.scattering)
        elapsed=perf_counter()-tick
        row=dict(method=name,dimension=op.hamiltonian.shape[0],assembly_seconds=assembly_seconds,
                 preparation_seconds=prep_seconds,energies=len(energies),evaluation_seconds=elapsed)
        if name.startswith('sparse'):
            row.update(hamiltonian_nonzeros=op.hamiltonian.nnz,
                       hamiltonian_storage_bytes=op.hamiltonian.data.nbytes+op.hamiltonian.indices.nbytes+op.hamiltonian.indptr.nbytes,
                       solver_diagnostics=solver.last_diagnostics)
        else:
            row['hamiltonian_storage_bytes']=op.hamiltonian.nbytes
        results.append(row); operators.append(op); solvers.append((np.array(amplitudes),np.array(scattering)))
    a,b=operators
    reference,candidate=solvers
    amplitude_error=float(np.linalg.norm(reference[0]-candidate[0])/np.linalg.norm(reference[0]))
    scattering_error=float(abs(reference[1]-candidate[1]).max())
    report=dict(
        host=socket.getfqdn(),provenance=provenance,lmax=lmax,angular_channels=len(channels.labels),
        radial_functions=radial.size,grid_points=len(radial.nodes)*len(channels.weights),
        potential_seconds=potential_seconds,methods=results,
        h_max_abs=float(abs(a.hamiltonian-b.hamiltonian.toarray()).max()),
        s_max_abs=float(abs(a.overlap-b.overlap.toarray()).max()),
        amplitudes_relative_norm=amplitude_error,scattering_max_abs=scattering_error,
        continuum_dyson_status='not available: analytic probe sources only',
        fcht_status='not computed',
        asymptotic_status='same Coulomb boundary for solver comparison; molecular tail convergence not claimed',
        scope='Numerical pilot at fixed neutral imported density; no physical molecular cross sections',
    )
    report['solver_checks_passed']=amplitude_error<2e-7 and scattering_error<2e-7
    if not report['solver_checks_passed']:
        raise ArithmeticError(report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial',type=Path,required=True)
    parser.add_argument('--final',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--lmax',type=int,default=3,choices=[2,3,4])
    args=parser.parse_args()
    if not any(host in socket.getfqdn().lower() for host in ['oracle','mac.homenet']):
        raise SystemExit('Run numerical benchmark on Oracle or MAC-STUDIO')
    report=run(args.initial,args.final,args.lmax)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
