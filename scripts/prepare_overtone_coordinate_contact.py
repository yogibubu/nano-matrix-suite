"""Coordinate half-density transport on the unchanged five parent labels."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import FluoroethyleneGeometry
from fit_curvilinear_fluoroethylene import inverse_torch
from matrix_trinity.normal_polyad_hw import point_map_contact_generators
from matrix_trinity.normal_rovib import contract_normal_operators,contract_normal_product
from matrix_trinity.occupation_operators import OccupationTransitionOperator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    target=a.output/'coordinate_contact.npz'
    if target.exists():print('RESUMED_COORDINATE_CONTACT');return
    import torch
    from torch.func import jacfwd
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    record=json.loads((a.campaign/'reference.json').read_text())
    source=a.campaign/'perturbative_normal_20261121_axial'
    upper=json.loads((source/'retained_plan.json').read_text())['upper']
    parents=[list(np.zeros(12,dtype=int))]+upper
    inverse=inverse_torch(FluoroethyleneGeometry(record));zero=torch.zeros(12)
    d1=jacfwd(inverse);d2=jacfwd(d1);d3=jacfwd(d2)
    linear=d1(zero).detach().numpy();second=d2(zero).detach().numpy();third=d3(zero).detach().numpy()
    if np.max(abs(linear-np.eye(12)))>1e-8:raise ValueError('point map lacks the common unit normal tangent')
    signs=np.array(record['mode_reflection_characters']);roundoff=[]
    for degree,tensor in ((2,second),(3,third)):
        char=signs.copy()
        for _ in range(degree):char=char[...,None]*signs
        roundoff.append(float(np.max(abs(tensor[char==-1]),initial=0)))
        if roundoff[-1]>1e-10:raise ValueError('point-map reflection covariance failed')
        tensor[char==-1]=0
    s1,s2=point_map_contact_generators(second,third,coordinate_id='common source Eckart normal tangent')
    projected=contract_normal_operators((s1,s2),parents)
    square=contract_normal_product(s1,s1,parents)
    tr=OccupationTransitionOperator((s1,),units='coordinate generator').transitions(np.array(parents),maximum_dense_bytes=256*1024**2)
    states=sorted(set(map(tuple,tr.final_occupations)));index={s:i for i,s in enumerate(states)}
    columns=np.zeros((len(states),len(parents)),complex)
    for initial,final,value in zip(tr.initial_rows,tr.final_occupations,tr.amplitudes):columns[index[tuple(final)],initial]+=value[0]
    np.savez_compressed(target,parents=parents,linear_map=linear,second_map=second,third_map=third,
        first_projected=projected[0],second_projected=projected[1],first_squared_projected=square,
        occupations=states,first_columns=columns)
    report=dict(host=host,parent_count=len(parents),new_electronic_jobs=0,
        map_owner='fit_curvilinear_fluoroethylene.inverse_torch',
        generator_owner='matrix_trinity.normal_polyad_hw.point_map_contact_generators',
        linear_tangent_error=float(np.max(abs(linear-np.eye(12)))),
        forbidden_reflection_roundoff=roundoff,
        first_antihermiticity=float(np.max(abs(projected[0]+projected[0].conj().T))),
        second_antihermiticity=float(np.max(abs(projected[1]+projected[1].conj().T))),
        generator_terms=[len(s1.terms),len(s2.terms)],sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    target.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
