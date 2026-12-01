#!/usr/bin/env python3
"""Save a reusable finite quartic state calculation from a portable modal field."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import solve_quartic_variational
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian,solve_sparse_banded_variational


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('field', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--energy-cutoff', type=float, required=True)
    p.add_argument('--shell-cutoff', type=int, required=True)
    p.add_argument('--levels', type=int, required=True)
    p.add_argument('--maximum-states', type=int, required=True)
    p.add_argument('--maximum-dense-mib', type=int, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--real-arithmetic', action='store_true')
    p.add_argument('--method',choices=('dense','banded'),default='dense')
    p.add_argument('--maximum-band-mib',type=int,default=2048)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.field, allow_pickle=False) as data:
        field = SAMVPT2Field(**{k: data[k].item() if data[k].ndim == 0 else data[k]
                               for k in data.files if k != 'field_sha256'})
        fingerprint = hashlib.sha256(field.cubic_cm.tobytes()+field.quartic_cm.tobytes()
                                     +field.frequencies_cm.tobytes()).hexdigest()
        if str(data['field_sha256']) != fingerprint:
            raise ValueError('modal field checksum mismatch')
    start = time.monotonic()
    print(json.dumps(dict(event='started', controls=vars(args)), default=str), flush=True)
    if args.method == 'banded':
        hamiltonian = build_sparse_quartic_hamiltonian(field,maximum_total_quanta=args.shell_cutoff,
            maximum_harmonic_energy_cm=args.energy_cutoff,maximum_states=args.maximum_states)
        states = solve_sparse_banded_variational(hamiltonian,level_count=args.levels,
            maximum_band_bytes=args.maximum_band_mib*1024**2,
            maximum_workspace_bytes=args.maximum_dense_mib*1024**2,workers=args.workers)
    else:
        states = solve_quartic_variational(field, maximum_total_quanta=args.shell_cutoff,
            maximum_harmonic_energy_cm=args.energy_cutoff, level_count=args.levels,
            maximum_states=args.maximum_states, maximum_dense_bytes=args.maximum_dense_mib*1024**2,
            workers=args.workers, real_arithmetic=args.real_arithmetic)
    def safe(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, dict): return {k: safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [safe(v) for v in value]
        return value
    diagnostics = {**states.diagnostics, 'elapsed_seconds': time.monotonic()-start,
                   'field_file_sha256': hashlib.sha256(args.field.read_bytes()).hexdigest()}
    vectors = states.eigenvectors.real if not np.any(states.eigenvectors.imag) else states.eigenvectors
    # Exclusive creation prevents a concurrent worker from replacing existing evidence.
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, basis=states.basis, energies_cm=states.energies_cm,
            eigenvectors=vectors, frequencies_cm=states.frequencies_cm,
            diagnostics_json=np.array(json.dumps(safe(diagnostics), allow_nan=False)),
            field_sha256=np.array(fingerprint))
    print(json.dumps(dict(event='complete', basis_size=len(states.basis),
        highest_excitation_cm=float(states.energies_cm[-1]-states.energies_cm[0]),
        maximum_residual_cm=float(np.max(states.diagnostics['residual_norms_cm'])),
        elapsed_seconds=time.monotonic()-start, output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())), flush=True)


if __name__ == '__main__':
    main()
