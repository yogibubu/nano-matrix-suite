"""Compare every diagonal, resonance matrix and eigenvector in two references."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_cascade_probabilities import reference_columns


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();old=np.load(a.baseline/'reference.npz');new=np.load(a.candidate/'reference.npz')
    np.testing.assert_array_equal(old['states'],new['states'])
    if int(old['block_count'])!=int(new['block_count']):raise ValueError('Different resonance block counts')
    errors={k:float(np.max(abs(old[k]-new[k]))) for k in ('frequencies_cm','energies_cm','deperturbed_cm','zero_point_cm')}
    h_error=0.
    for i in range(int(old['block_count'])):
        np.testing.assert_array_equal(old[f'indices_{i}'],new[f'indices_{i}'])
        h_error=max(h_error,float(np.max(abs(old[f'h_{i}']-new[f'h_{i}']))))
    c0=reference_columns(old);c1=reference_columns(new)
    phase=np.asarray(c0.conjugate().multiply(c1).sum(axis=0)).ravel()
    c1=c1.multiply(np.exp(-1j*np.angle(phase))[None,:]);coefficient_error=float(abs(c1-c0).max())
    if max(errors.values())>1e-8 or h_error>1e-8 or coefficient_error>1e-8:
        raise ValueError('Complete fixed-operator comparison failed')
    legacy=json.loads((a.baseline/'preparation_status.json').read_text())
    native=json.loads((a.candidate/'preparation_status.json').read_text())
    report=dict(verified=True,states=len(old['states']),resonance_blocks=int(old['block_count']),
        largest_polyad=legacy['largest_polyad'],maximum_errors_cm=errors,maximum_hamiltonian_error_cm=h_error,
        maximum_phase_aligned_eigenvector_coefficient_error=coefficient_error,
        legacy_seconds=legacy['seconds'],native_seconds=native['seconds'],
        observed_assembly_ratio=legacy['seconds']/native['seconds'],
        scope='Same complete finite molecular operator; every diagonal and selected resonance matrix compared. Both perf_counter timings include preparation and archive writing. Native archive omits rejected-candidate rows, so this is a combined contraction/serialization workflow comparison, not a pure kernel speedup. Host resource loads differ. Production keeps the original qualified reference.',
        no_virtual_truncation=True,new_electronic_jobs=0,
        source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
            (a.baseline/'reference.npz',a.candidate/'reference.npz',a.candidate/'native_assembly.json',Path(__file__))})
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
