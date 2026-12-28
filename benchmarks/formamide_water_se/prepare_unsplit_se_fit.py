"""Prepare a native MORPHEUS fit from complete-block isotope DVR results.

Raw experimental constants are preserved. The established fit owner applies
the declared planar equilibrium projection and its covariance afterwards.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('template','output','parent-result','parent-partition','isotope-campaign'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--active-total-degree',type=int,default=10)
    parser.add_argument('--result-root',type=Path)
    parser.add_argument('--require-contraction',action='store_true')
    parser.add_argument('--predicate-width-policy',choices=['physical_limits','inherit'],default='physical_limits')
    args=parser.parse_args()
    config=json.loads(args.template.read_text());out=args.output;out.mkdir(parents=True,exist_ok=True)
    with Path(config['observations']).open() as stream:
        reader=csv.DictReader(stream);rows=list(reader);columns=reader.fieldnames
    provenance={}
    for row in rows:
        name=row['label']
        if name=='parent':
            result_path=args.parent_result;partition_path=args.parent_partition
        else:
            result_path=(args.result_root/name/'result.json' if args.result_root else
                args.isotope_campaign/name/'P10/result.json')
            partition_path=args.isotope_campaign/name/'partition.npz'
        result=json.loads(result_path.read_text())
        if result['active_total_degree']!=args.active_total_degree or result['new_QM']!=0:
            raise ValueError('Identical declared nuclear basis and frozen electronic field required')
        if args.require_contraction:
            if not result.get('contraction_converged',False):
                raise ValueError('Isotope contraction has not passed its convergence control: '+name)
            if name=='parent' and max(map(abs,result['parent_full_space_difference_MHz']))>=.001:
                raise ValueError('Parent contraction does not recover the complete native calculation')
        rotation=next(r for r in result['rotation'] if r['variant']=='matched_VPT2_plus_DVR')
        if rotation['max_residual_cm']>=1e-8:raise ValueError('Native rotational eigenproblem not converged')
        Be=np.linalg.eigvalsh(np.load(partition_path)['equilibrium_tensor_MHz'])[::-1]
        delta=np.array(rotation['ABC_MHz'])-Be
        for i,axis in enumerate('ABC'):row[f'delta_{axis}_MHz']=format(delta[i],'.16g')
        row['correction_convention']='subtract'
        row['correction_source']=f'Isotope-specific native full-field VPT2 minus matched four-LAM counterterm plus complete-17-transverse-block DVR; P{args.active_total_degree} q21 k7 w41; basis uncertainty under assessment'
        provenance[name]=dict(result=str(result_path),result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
            partition_sha256=hashlib.sha256(partition_path.read_bytes()).hexdigest(),DeltaVib_MHz=delta.tolist(),
            nuclear_basis_convergence_claimed=False)
    observation_path=out/'observations_corrected.csv'
    with observation_path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    old_distance=config['distance_limit_A'];old_angle=config['angle_limit_deg']
    for spec in config['references'].values():
        centers=json.loads(Path(spec['centers']).read_text())
        for pair,sigmas in spec['initial_sigmas'].items():
            if args.predicate_width_policy=='physical_limits':
                spec['initial_sigmas'][pair]=[.5 if center['pattern'].startswith('A(') else .003 for center in centers]
            else:
                spec['initial_sigmas'][pair]=[s*((.5/old_angle) if center['pattern'].startswith('A(')
                    else (.003/old_distance)) for s,center in zip(sigmas,centers)]
    config.update(observations=str(observation_path.resolve()),distance_limit_A=.003,angle_limit_deg=.5,
        parent_priority=1000,planar_projection=True,initial_predicate_policy=args.predicate_width_policy)
    if args.predicate_width_policy=='physical_limits':config['max_rounds']=max(config['max_rounds'],50)
    (out/'request.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'hybrid_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (out/'qualification.json').write_text(json.dumps(dict(new_QM=0,
        equilibrium_reference='planar',native_owner='MORPHEUS ORACLE/SMITH ESALC-C',
        basis_uncertainty_under_assessment=True,final_model_not_yet_adopted=True,
        template_sha256=hashlib.sha256(args.template.read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':main()
