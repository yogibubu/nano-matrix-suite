"""Reuse one frozen analytic geometry field for all isotope nuclear metrics."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','output','model','surface','partitions','mass-file'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--labels',nargs='+',default=['13C','15N','D_syn','D_anti','18Ow','D_wfree','D_wbond'])
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import run_normal_parent_active as base
    import matrix_smith,matrix_dvr
    overlay=Path(__file__).resolve().parent/'runtime'
    matrix_smith.__path__.insert(0,str(overlay/'matrix_smith'))
    matrix_dvr.__path__.insert(0,str(overlay/'matrix_dvr'))
    import matrix_smith.eckart_jet as eckart
    import matrix_dvr.full_metric as metric
    importlib.reload(eckart);importlib.reload(metric)
    from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
    from matrix_dvr.schur_bath import conditional_quadratic_bath
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy_grid

    request=json.loads((args.source/'request.json').read_text())
    for path,key in [(args.model,'model_sha256'),(args.surface,'minimum_surface_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=request[key]:
            raise ValueError('Frozen electronic field differs')
    q=np.load(args.source/'fields.npz')['q']
    masses=json.loads(args.mass_file.read_text())['mass_sets']
    parts={name:np.load(args.partitions/name/'partition.npz') for name in args.labels}
    model=base.PeriodicQuadraticBath.from_dict(json.loads(args.model.read_text()))
    surface=periodic_surface_from_dict(json.loads(args.surface.read_text()))
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads(
        (root/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    manifest=dict(source_request_sha256=hashlib.sha256((args.source/'request.json').read_bytes()).hexdigest(),
        mass_file_sha256=hashlib.sha256(args.mass_file.read_bytes()).hexdigest(),labels=args.labels,new_QM=0,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(eckart.__file__),Path(metric.__file__),Path(sys.modules[mean_tree_bath_jets.__module__].__file__))},
        partition_sha256={name:hashlib.sha256((args.partitions/name/'partition.npz').read_bytes()).hexdigest() for name in args.labels})
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    serialized=json.dumps(manifest,indent=2)+'\n'
    if (out/'request.json').exists() and (out/'request.json').read_text()!=serialized:
        raise ValueError('Isotope campaign checkpoint belongs to another immutable request')
    (out/'request.json').write_text(serialized)
    native=out/'geometry_chunks';native.mkdir(exist_ok=True)
    for start in range(0,len(q),250):
        path=native/f'{start:06d}.npz';points=q[start:start+250]
        if not path.exists():
            v=model.evaluate(points);part=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16])
            part['bath_order']=np.array(request['bath_order'])
            raw=mean_tree_bath_jets(chart.path,points,v['response'],v['response_first'],part,second=False)
            H=np.zeros((len(points),17,17));H[:,:2,:2]=part['explicit_hessian'];H[:,2:,2:]=part['fast_hessian']
            temp=path.with_suffix('.tmp.npz')
            np.savez_compressed(temp,q=points,geometry_A=raw['geometry_A'],D=raw['first'].reshape(len(points),9,3,21),
                H17=H,H2=part['explicit_hessian'],BO=surface.evaluate(points,allow_extrapolation=True))
            temp.replace(path)
        with np.load(path) as z:
            data={k:z[k] for k in z.files}
        if not np.array_equal(data['q'],points):raise ValueError('Geometry checkpoint quadrature differs')
        for name in args.labels:
            folder=out/name/'chunks';folder.mkdir(parents=True,exist_ok=True)
            dest=folder/path.name
            if dest.exists():continue
            m=np.array(masses[name]);D=data['D']
            canonical=eckart.mass_eckart_first_grid(data['geometry_A'],parts[name]['reference_geometry_A'],m,D[...,:4])
            G=metric.cartesian_internal_rotation_metric_grid(canonical['coordinates_angstrom'],m,canonical['tangents'])['kinetic_cm']
            sign,logdet=np.linalg.slogdet(G)
            if np.any(sign<=0):raise ValueError('Nonpositive isotope metric')
            zpe=transverse_zero_point_energy_grid(data['geometry_A'],m,D[...,4:].reshape(len(points),27,17),data['H17']/219474.6313632)
            temp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(temp,q=points,G=G,log_volume=-.5*logdet,ZPE_cm=zpe.zero_point_cm,
                frequencies_cm=zpe.frequencies_cm,BO=data['BO'],H2=data['H2'])
            temp.replace(dest)
        print(json.dumps(dict(stage='isotope_analytic_metrics',completed=start+len(points),total=len(q),isotopologues=len(args.labels))),flush=True)
    for name in args.labels:
        folder=out/name;data={k:[] for k in ('q','G','log_volume','ZPE_cm','frequencies_cm','BO','H2')}
        for path in sorted((folder/'chunks').glob('*.npz')):
            with np.load(path) as z:
                for key in data:data[key].append(z[key])
        data={k:np.concatenate(v) for k,v in data.items()}
        if not np.array_equal(data['q'],q):raise ValueError('Isotope quadrature incomplete')
        np.savez_compressed(folder/'unsplit_fields.npz',**{k:data[k] for k in ('q','G','log_volume','ZPE_cm','frequencies_cm')})
        np.savez_compressed(folder/'fields.npz',q=q,BO=data['BO'],H2=data['H2'])
        spec=dict(request,isotopologue=name,masses_amu=masses[name],isotope_integration_manifest=manifest)
        (folder/'request.json').write_text(json.dumps(spec,indent=2)+'\n')
        shutil.copyfile(args.partitions/name/'partition.npz',folder/'partition.npz')
    print(json.dumps(dict(stage='isotope_analytic_fields_ready',labels=args.labels,new_QM=0)),flush=True)


if __name__=='__main__':main()
