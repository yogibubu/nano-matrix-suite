"""Add acquired F1/F2 to copies of the original qualified water jets.

Reuses the original molecular coordinate/energy owner. Original artifacts
are never overwritten; no electronic acquisition or refit is performed.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();host=require_compute_host()
    spec=importlib.util.spec_from_file_location('water_coordinate_owner',a.source/'build_operators.py')
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    import torch
    fields=json.loads((a.source/'fitted_fields.json').read_text())['fields'];a.output.mkdir(exist_ok=True)
    for iso,masses in [('H2O',[15.9949146,1.00782504,1.00782504]),('HDO',[15.9949146,1.00782504,2.01410177812])]:
        for label,field in fields.items():
            if label not in ('fine','coarse'):continue
            s0=b.tensor(field['reference_internal']);mass=b.tensor(masses);zero=b.tensor(np.zeros(3))
            ref=b.center(b.raw(s0),mass);x=ref.numpy();m=np.asarray(masses)
            inertia=np.sum(m[:,None]*x*x)*np.eye(3)-np.einsum('i,ia,ib->ab',m,x,x)
            _,principal=np.linalg.eigh(inertia);principal[:,0]*=np.linalg.det(principal)
            principal=b.tensor(principal)
            def embedded(s):return b.center(b.raw(s),mass)@b.local_eckart_rotation_torch(b.center(b.raw(s),mass),ref,mass)@principal
            d=b.derive(embedded,1,s0);metric=b.KIN*np.linalg.inv(np.einsum('a,ais,ait->st',m,d,d))
            def energy(s):return b.EH*b.poly(s-s0,field['energy_exponents'],b.tensor(field['energy_coefficients_hartree']))
            h=b.derive(energy,2,s0);ev,u=np.linalg.eigh(metric);root=(u*np.sqrt(ev))@u.T
            ev,u=np.linalg.eigh(root@h@root);w=np.sqrt(ev);t=b.tensor(root@u/np.sqrt(w)[None,:])
            x0=embedded(s0).detach();tangent=b.tensor(d)@t
            for chart in ('curvilinear','rectilinear'):
                original=a.source/f'operators_{iso}_{label}_{chart}.npz';target=a.output/original.name
                if target.exists():print('RESUME',target,flush=True);continue
                data=dict(np.load(original))
                def e(q):
                    s=s0+t@q if chart=='curvilinear' else b.internals(x0+torch.einsum('ais,s->ai',tangent,q))
                    return energy(s)
                f1=b.derive(e,1,zero);f2=b.derive(e,2,zero)
                # A source-coordinate/phase mismatch is fatal, not silently
                # repaired by matching frequencies alone.
                if not np.allclose(b.derive(e,3,zero),data['F3'],atol=1e-8,rtol=1e-10):
                    raise ValueError('saved water jets and coordinate owner differ')
                data.update(F1=f1,F2=f2)
                np.savez_compressed(target,**data)
                print(json.dumps(dict(host=host,artifact=str(target),force_max_cm=float(np.max(abs(f1))),curvature_residual_cm=float(np.max(abs(f2-np.diag(w)))),electronic_evaluations=0)),flush=True)


if __name__=='__main__':main()
