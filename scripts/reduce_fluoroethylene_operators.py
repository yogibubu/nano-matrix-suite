"""Matched-basis operator means and nested retained-space controls."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host

OPERATORS=('hamiltonian_cm','overlap','coriolis_cm','rotational_cm','dipole_debye')
BASIS=('precontraction_coefficients','product_configurations','product_normal_parents',
       'reference_energies_cm','reference_characters','field_sha256')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--retained',nargs='+',type=int,default=[])
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    if len({path.resolve() for path in a.raw})!=len(a.raw):raise ValueError('duplicate replicate input; no weighted reuse is allowed')
    first=np.load(a.raw[0]);meta=json.loads(a.raw[0].with_suffix('.json').read_text())
    raw={key:np.zeros_like(first[key]) for key in OPERATORS};inputs=[]
    for path in a.raw:
        data=np.load(path);record=json.loads(path.with_suffix('.json').read_text())
        for key in BASIS:
            if not np.array_equal(first[key],data[key]):raise ValueError('exactly matched reference basis required: '+key)
        if record['reference_sha256']!=meta['reference_sha256']:raise ValueError('reference models differ')
        for key in OPERATORS:raw[key]+=data[key]/len(a.raw)
        inputs.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            driver_sha256=record['driver_sha256'],samples=record['samples'],seed=record['seed']))
    sizes=a.retained or [len(raw['hamiltonian_cm'])]
    for size in sizes:
        if not 1<size<=len(raw['hamiltonian_cm']):raise ValueError('retained space out of range')
        name=f'CH2CHF_matched_mean{len(inputs)}_v{size}';path=a.output/(name+'_raw.npz')
        if path.exists():raise ValueError('preserve existing matched-space checkpoint')
        reduced={key:value[...,:size,:size] for key,value in raw.items()}
        basis={key:first[key] for key in BASIS}
        basis['precontraction_coefficients']=basis['precontraction_coefficients'][:,:size]
        basis['reference_energies_cm']=basis['reference_energies_cm'][:size]
        basis['reference_characters']=basis['reference_characters'][:size]
        np.savez_compressed(path,**reduced,**basis)
        record=dict(meta);record.update(host=host,retained_vibrations=size,operator_mean=True,
            replicate_inputs=inputs,total_samples=sum(x['samples'] for x in inputs),
            driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            scope='operator mean before diagonalization; identical reference columns; retained-space cuts use the same quadrature estimates')
        path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
        e,u=eigh(reduced['hamiltonian_cm']);wave=basis['precontraction_coefficients']@u
        parents=basis['product_normal_parents'][np.argmax(abs(wave)**2,axis=0)]
        report=dict(provenance=record,ground_energy_cm=float(e[0]),origins_cm=(e-e[0]).tolist(),
            dominant_normal_parents=parents.tolist(),dominant_weights=np.max(abs(wave)**2,axis=0).tolist())
        (a.output/(name+'_summary.json')).write_text(json.dumps(report,indent=2)+'\n')
        print('MATCHED',name,(e-e[0])[:8].tolist(),flush=True)


if __name__=='__main__':main()
