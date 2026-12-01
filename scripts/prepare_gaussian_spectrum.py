#!/usr/bin/env python3
"""Prepare a reusable Gaussian spectral window for any supplied quartic field."""
import argparse
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian
from matrix_trinity.vibronic_spectral_cache import (
    acquire_gaussian_spectrum, prepare_lowest_spectrum, save_gaussian_spectrum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('field', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--energy-cutoff', type=int, required=True)
    p.add_argument('--shell-cutoff', type=int, default=40)
    p.add_argument('--maximum-states', type=int, default=50000)
    p.add_argument('--target-max', type=float, required=True)
    p.add_argument('--sigma', type=float, required=True)
    p.add_argument('--density-tolerance', type=float, default=1e-16)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--memory-gib', type=int, default=128)
    p.add_argument('--required-hostname', default='oracle')
    p.add_argument('--prepared-harmonic-diagonals', type=Path)
    p.add_argument('--lowest-states', type=Path)
    p.add_argument('--method',choices=('dense','mkl-dense','sliced'),default='dense')
    p.add_argument('--mkl-library',type=Path)
    p.add_argument('--slice-processes',type=int,help='default: up to 16 processes with two workers each')
    p.add_argument('--levels-per-slice',type=int,default=128)
    p.add_argument('--work-directory',type=Path)
    args = p.parse_args()
    if socket.gethostname().split('.')[0] != args.required_hostname.split('.')[0]:
        p.error('spectral acquisition requires the specified computation host')
    if args.memory_gib <= 0 or args.workers <= 0:
        p.error('positive memory and worker budgets required')
    resource.setrlimit(resource.RLIMIT_AS, (args.memory_gib*1024**3,)*2)
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.field, allow_pickle=False) as data:
        field = SAMVPT2Field(**{k:data[k].item() if data[k].ndim==0 else data[k]
            for k in data.files if k!='field_sha256'})
    diagonal = None
    if args.prepared_harmonic_diagonals:
        with np.load(args.prepared_harmonic_diagonals, allow_pickle=False) as data:
            diagonal = data[f'diagonal_{args.energy_cutoff}']
    started = time.monotonic()
    print(json.dumps(dict(event='started', host=socket.gethostname(), controls=vars(args)), default=str), flush=True)
    h = build_sparse_quartic_hamiltonian(field, maximum_total_quanta=args.shell_cutoff,
        maximum_harmonic_energy_cm=args.energy_cutoff, maximum_states=args.maximum_states,
        maximum_sparse_bytes=1024**3, prepared_harmonic_diagonal_cm=diagonal)
    print(json.dumps(dict(event='Hamiltonian ready', rows=len(h.basis), nonzeros=h.matrix_cm.nnz,
        seconds=time.monotonic()-started)), flush=True)
    spectrum = (prepare_lowest_spectrum(h, args.lowest_states, workers=args.workers)
        if args.lowest_states else acquire_gaussian_spectrum(h,
            target_max_cm=args.target_max, gaussian_sigma_cm=args.sigma,
            tolerance_per_strength=args.density_tolerance, workers=args.workers,
            maximum_workspace_bytes=args.memory_gib*1024**3//2,method=args.method,
            mkl_library=args.mkl_library,slice_processes=args.slice_processes,
            levels_per_slice=args.levels_per_slice,
            work_directory=args.work_directory or Path(str(args.output)+'.work'),
            progress=lambda item: print(json.dumps(item),flush=True)))
    save_gaussian_spectrum(spectrum, args.output)
    print(json.dumps(dict(event='complete', seconds=time.monotonic()-started,
        diagnostics=spectrum.diagnostics, output=str(args.output))), flush=True)


if __name__=='__main__':
    main()
