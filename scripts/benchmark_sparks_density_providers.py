#!/usr/bin/env python3
"""Bounded real-molecule AO-provider scaling tests using existing FCHK files.

No SCF, electronic derivative acquisition or cross section is computed.
Recorded grid-time extrapolations are estimates, not full-grid measurements.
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
from matrix_sparks.continuum import AODensityGradient,AOHartreePotential


def run(paths):
    report=dict(host=socket.getfqdn(),points_per_repeat=512,repetitions=3,results=[])
    for path in paths:
        tick=perf_counter()
        state=electronic_state_from_gaussian_fchk(path)
        density=AODensityGradient(state)
        hartree=AOHartreePotential(state)
        setup=perf_counter()-tick
        rng=np.random.default_rng(261026)
        directions=rng.normal(size=(512,3))
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        # Probe both the molecular region and diffuse tail at fixed total count.
        points=state.coordinates_bohr[np.arange(512)%len(state.atomic_numbers)]
        points=points+directions*np.geomspace(.1,20,512)[:,None]
        timings={'density_gradient':[],'hartree':[]}
        for repeat in range(4):
            for label,provider in [('density_gradient',density),('hartree',hartree)]:
                tick=perf_counter(); values=provider(points); elapsed=perf_counter()-tick
                if repeat:
                    timings[label].append(elapsed)
                if label=='hartree' and (np.any(values<=0) or not np.all(np.isfinite(values))):
                    raise ArithmeticError('Invalid sampled Hartree field')
        row=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 atoms=len(state.atomic_numbers),basis_functions=len(state.overlap_ao),
                 cartesian=hartree.molecule.cart,setup_seconds=setup,
                 density_gradient_median_seconds=float(np.median(timings['density_gradient'])),
                 hartree_median_seconds=float(np.median(timings['hartree'])),
                 hartree_batch_points=hartree.batch_size,
                 electron_number=hartree.electron_number,
                 potential_grid_estimate_points=118080,
                 no_electronic_job=True)
        row['hartree_linear_grid_time_estimate_seconds']=row['hartree_median_seconds']*118080/512
        report['results'].append(row)
        print(json.dumps(row),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not any(host in socket.getfqdn().lower() for host in ['oracle','mac.homenet']):
        raise SystemExit('Run provider benchmarks on Oracle or MAC-STUDIO')
    report=run(args.inputs)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
