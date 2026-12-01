"""Qualify raw GDV cuts and rotational fields without polynomial tails."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_gf import qualify_tabulated_pair_vscf
from matrix_smith.curvilinear_tunneling import mass_eckart_align
from matrix_rovib.qcent import inertia_tensor_amuA2
from acquire_extension import assess_recovery_controls


def qualify(plan_path,energy_path,out,*,grid_sizes=(31,63,127),energy_tolerance=1e-3,
            tensor_tolerance_MHz=1e-4,boundary_tolerance=1e-6,domain_probe_fractions=()):
    plan=json.loads(Path(plan_path).read_text());energies=json.loads(Path(energy_path).read_text())
    values=energies['energies_hartree']
    fractions=np.asarray(domain_probe_fractions,float)
    if fractions.ndim!=1 or not np.all(np.isfinite(fractions)) or np.any(fractions<=0) or np.any(fractions>1):
        raise ValueError('domain probe fractions must lie in (0,1]')
    if len(values)!=len(plan['samples']):raise ValueError('sampling and QC result sizes differ')
    masses=np.asarray(plan['masses_amu']);origins=[(value,s) for value,s in zip(values,plan['samples'],strict=True)
        if value is not None and s['dimensionless_transverse_coordinates']==[0.]]
    _,reference=min(origins,key=lambda row:row[0]);reference=np.asarray(reference['geometry_angstrom'])
    records=[]
    with threadpool_limits(limits=1):
        for declaration in plan['components']:
            for image in range(len(plan['path_coordinates_sqrt_amu_angstrom'])):
                samples=sorted([(s,value) for s,value in zip(plan['samples'],values,strict=True)
                    if s['component']==declaration['component'] and s['path_index']==image and value is not None],
                    key=lambda row:row[0]['dimensionless_transverse_coordinates'][0])
                q=np.array([s['dimensionless_transverse_coordinates'][0] for s,_ in samples]);energy=np.array([value for _,value in samples])
                radii=sorted(v for v in q if v>=1.5 and -v in q)
                if radii:
                    # Numerical wall probes may lie inside the measured support;
                    # this does not certify the interpolant between QC nodes.
                    radii=sorted(set(radii)|set(float(radii[-1]*f) for f in fractions))
                base=dict(component=declaration['component'],mode_one_based=declaration['transverse_mode_one_based'],path_index=image,
                    sampled_minimum=float(q[0]),sampled_maximum=float(q[-1]),sample_count=len(q))
                if len(radii)<3:
                    records.append(dict(base,qualified=False,pending=True,reason='fewer than three complete nested sampled domains'))
                    continue
                tensors=[]
                for sample,_ in samples:
                    xyz=mass_eckart_align(np.asarray(sample['geometry_angstrom']),reference,masses)
                    xyz-=np.sum(masses[:,None]*xyz,axis=0)/sum(masses)
                    tensors.append(505379.0090099937*np.linalg.inv(inertia_tensor_amuA2(masses,xyz)))
                tensors=np.asarray(tensors)
                potential=(energy-energy[np.flatnonzero(q==0)[0]])*219474.6313705
                evaluator=lambda state:state.contract_field((0,),(q,),tensors)
                state,report=qualify_tabulated_pair_vscf([q],[potential],[.5*declaration['frequencies_cm-1'][image]],
                    domains=[[[-r,r]] for r in radii],grid_sizes=grid_sizes,
                    energy_tolerance=energy_tolerance,boundary_tolerance=boundary_tolerance,
                    moment_powers=[(1,),(2,)],moment_tolerance=1e-4,
                    observable_evaluator=evaluator,observable_tolerance=tensor_tolerance_MHz)
                records.append(dict(base,qualified=report['qualified'],pending=False,numerical=report,
                    energy_cm=state.energy,rotational_tensor_MHz=evaluator(state).tolist(),
                    requested_next_radius=None if report['qualified'] else 1.5*radii[-1]))
    completed=[r for r in records if not r.get('pending')]
    consistency=assess_recovery_controls(plan,energies) if energies.get('independent_recovery_controls') else None
    result=dict(schema='matrix.lock.sampled_domain_qualification.v1',
        source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (plan_path,energy_path)},
        electronic_model=energies['electronic_model'],available_qc_points=sum(v is not None for v in values),
        total_requested_points=len(values),cuts=records,
        qc_consistency=consistency,
        pointwise_one_mode_qualified=bool(completed and len(completed)==len(records) and all(r['qualified'] for r in records)
            and (consistency is None or consistency['qualified'])),
        complete_nmode_qualified=False,
        scope='pointwise one-mode sampled-potential and tensor qualification; coupled pair, path and electronic-model uncertainties require separate evidence')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    summary=dict(available=result['available_qc_points'],total=len(values),cuts_complete=len(completed),
        cuts_qualified=sum(r['qualified'] for r in records),cuts=len(records),
        maximum_last_domain_energy_change_cm=max((r['numerical']['domain_changes'][-1]['energy'] for r in completed),default=None))
    print(json.dumps(summary),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--energies',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--domain-probe-fractions',type=float,nargs='*',default=[])
    args=parser.parse_args();qualify(args.plan,args.energies,args.out,domain_probe_fractions=args.domain_probe_fractions)
