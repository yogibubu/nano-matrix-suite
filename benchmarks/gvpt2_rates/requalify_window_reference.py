"""Requalify a saved-field explicit/statistical window on a compute host.

Rebuild missing Hamiltonian checkpoints from the unchanged electronic field,
complete even projectors, and carry the same virtual Fermi partition into the
native transition operator. Existing source calculations remain separate.
"""
import argparse
from pathlib import Path
import json
import socket
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmarks/mode_blocks'))
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
import run_prepared_molecular_cascade as preparation
import benchmark_energy_grained_cascade as benchmark
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','output','requalification-command'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cutoff-cm',type=float,required=True)
    p.add_argument('--quanta',type=int,required=True)
    p.add_argument('--maximum-states',type=int,required=True)
    p.add_argument('--windows-cm',type=float,nargs='+',required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--reference-output',type=Path)
    a=p.parse_args()
    assert socket.gethostname()==a.compute_host=='oracle.sns.it'
    a.output.mkdir(parents=True,exist_ok=True)
    original_dir=a.output/'original_hamiltonian';original_dir.mkdir(exist_ok=True)
    import prepare_native_cascade_case as native_assembly
    from spectator_effective_operator import SpectatorEffectiveOperator
    native_assembly.ASSEMBLY_WORKERS=a.workers
    native_assembly.NativeEffectiveOperator=SpectatorEffectiveOperator
    preparation.solve_sonic_gvpt2=native_assembly.accelerated
    result,field,prop,modal,full=preparation.prepare(a.case/'field.npz',a.case/'dipole.npz',
        a.cutoff_cm,a.quanta,a.maximum_states,original_dir)
    from verify_cascade_probabilities import reference_columns
    saved=original_dir/'reference.npz'
    if not saved.exists():
        states=np.asarray(result.states);lookup={s:i for i,s in enumerate(result.states)}
        exclusions=_direct_polyad_exclusions(result)
        pairs=np.array(sorted({(min(lookup[x],lookup[y]),max(lookup[x],lookup[y]))
            for x,ys in exclusions.items() if x in lookup for y in ys if y in lookup and x!=y}),np.int64).reshape(-1,2)
        data=dict(states=states,frequencies_cm=result.frequencies_cm,energies_cm=result.energies_cm,
                  deperturbed_cm=result.deperturbed_cm,zero_point_cm=result.zero_point_cm,
                  identity=str(json.loads((original_dir/'polyads.json').read_text())['identity']),
                  block_count=len(result.blocks),explicit_resonance_pairs=pairs)
        for k,b in enumerate(result.blocks):
            data[f'indices_{k}']=np.asarray(b['indices'],int);data[f'h_{k}']=b['hamiltonian_cm']
            data[f'c_{k}']=np.asarray(b['eigenvectors'])[:,b['basis_to_root']]
        columns=reference_columns(data);carrier=np.flatnonzero((result.frequencies_cm>=2800)&(result.frequencies_cm<=3400))
        rows=[lookup[tuple(np.eye(len(modal[0]),dtype=int)[i])] for i in carrier]
        weights=np.sum(full.first[:,carrier]**2,axis=0)
        initial=np.asarray(abs(columns[rows,:]).power(2).T@weights).ravel();initial/=initial.sum()
        np.savez_compressed(original_dir/'preparation.npz',identity=data['identity'],initial_population=initial,
                            frequency_edges_cm=np.arange(0,3601,10),energies_cm=result.energies_cm)
        np.savez_compressed(saved,**data)
    repaired=a.reference_output or a.output/'qualified_reference'
    command=[sys.executable,str(a.requalification_command),'--compute-host',a.compute_host,'--case',str(a.case),
             '--model',str(original_dir),'--archive',str(original_dir),'--output',str(repaired),
             '--workers',str(a.workers),'--reference-only']
    subprocess.run(command,check=True)
    with np.load(repaired/'model/reference.npz') as z:
        states=tuple(map(tuple,z['states']));blocks=[]
        for k in range(int(z['block_count'])):
            ix=z[f'indices_{k}'];blocks.append(dict(indices=ix,hamiltonian_cm=z[f'h_{k}'],
                eigenvectors=z[f'c_{k}'],basis_to_root=np.arange(len(ix))))
        new=SimpleNamespace(**vars(result))
        new.states=states;new.blocks=tuple(blocks);new.energies_cm=z['energies_cm'];new.deperturbed_cm=z['deperturbed_cm']
        new.zero_point_cm=float(z['zero_point_cm'])
        new.direct_resonance_states=tuple((states[i],states[j]) for i,j in z['explicit_resonance_pairs'])
        new.virtual_fermi_shifts=z['virtual_fermi_shifts'];new.virtual_fermi_zero_cm=float(z['virtual_fermi_zero_cm'])
    # The benchmark receives the qualified root and virtual spaces together.
    # Its native journal is newly hashed; no old rates or amplitudes are read.
    benchmark.prepare=lambda *unused:(new,field,prop,modal,full)
    out=a.output/'window_cascade'
    args=['benchmark_energy_grained_cascade.py','--field',str(a.case/'field.npz'),'--dipole',str(a.case/'dipole.npz'),
          '--output',str(out),'--energy-window-cm',str(max(a.windows_cm)-100),str(max(a.windows_cm)+100),
          '--harmonic-cutoff-cm',str(a.cutoff_cm),'--quanta',str(a.quanta),'--maximum-states',str(a.maximum_states),
          '--workers',str(a.workers),'--backend','native','--source-batch-size','32',
          '--grain-widths-cm','25','--compute-host',a.compute_host,'--reachable-only']
    for window in sorted(set(a.windows_cm)-{max(a.windows_cm)}):
        args+=['--additional-energy-window-cm',str(window-100),str(window+100)]
    sys.argv=args
    benchmark.main()


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
