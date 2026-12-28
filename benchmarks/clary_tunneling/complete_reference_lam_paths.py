"""Finite internal anharmonic fields on existing NH3/OH+CH4 IRC geometries.

LAM DVR observation plans are unchanged. Higher derivative packets are finite
local samplings of the published analytic PES, not electronic jobs or DVR grid
acquisitions. Negative SAM curvatures are never clipped or replaced.
"""
import argparse,json,time,hashlib
import numpy as np
from qualify_alternative_reactions import ROOT,DIRECTORY,SPECS,PublicSurface,serial
from qualify_pas_hch4 import Provider,native_metric_jet,CM_PER_HARTREE,SonicVPT2Input
from hch4_statistical_fields import intrinsic_restriction
from matrix_smith import read_gic_definition_from_xyzin
from matrix_gf import acquire_tiered_anharmonic
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field

DEST=ROOT/'docs/reports/reference_sctst_sct_lam_20261025'


def connected_valid_rows(record,exclude_bath=()):
    rows=sorted(record['points']+record['rejected_fields'],key=lambda r:r['arc_A_sqrt_amu'])
    flags=[]
    for r in rows:
        w=np.delete(np.array(r['frequencies_cm']),exclude_bath)
        flags.append(bool(np.all(w>0)))
    center=next(i for i,r in enumerate(rows) if r['arc_A_sqrt_amu']==0.)
    if not flags[center]:raise ValueError('SAM surface is unstable at the saddle')
    left=right=center
    while left>0 and flags[left-1]:left-=1
    while right+1<len(rows) and flags[right+1]:right+=1
    return rows[left:right+1], [dict(arc_A_sqrt_amu=r['arc_A_sqrt_amu'],SAM_positive=ok)
        for r,ok in zip(rows,flags) if r not in rows[left:right+1]]


def acquire(case):
    started=time.perf_counter();folder=DEST/case/'owner_aligned_fields';folder.mkdir(parents=True,exist_ok=True)
    source=DIRECTORY/case;data=json.loads((source/'path.json').read_text());exclude=(0,) if case=='OH_CH4' else ()
    rows,outside=connected_valid_rows(data,exclude);spec=SPECS[case];masses=np.array(spec['masses']);roots=np.repeat(np.sqrt(masses),3)
    plan=dict(schema='matrix.lam_reactive.frozen_internal_path_fields.v3',case=case,
        source_path_sha256=hashlib.sha256((source/'path.json').read_bytes()).hexdigest(),
        source_chart_sha256=hashlib.sha256((source/'TS.xyzin').read_bytes()).hexdigest(),
        existing_IRC_geometries_only=True,source_field_budget=25,derivative_geometries=[r['arc_A_sqrt_amu']for r in rows],
        derivative_steps_dimensionless=[.04,.06],kinetic_metric_step=.015,
        coverage='full cubic and repeated-index quartic; four-distinct quartics zero',
        coordinate_symmetry_cap='Cs',chart_policy='current owner bond-change analysis of frozen maximum-Cs TS definition; same chemical coordinates at every IRC node',negative_SAM_frequencies_clipped=False,
        source_LAM_DVR_plan_changed=False,new_electronic_jobs=0,
        excluded_source_bath_indices=list(exclude),node_tube_rule='connected SAM-positive component of the frozen IRC containing TS')
    target=folder/'field_plan.json'
    if target.exists() and json.loads(target.read_text())!=plan:raise ValueError('field plan changed; no adaptive acquisition permitted')
    target.write_text(json.dumps(plan,indent=2)+'\n')
    definition=read_gic_definition_from_xyzin(source/'TS.xyzin')
    from matrix_smith.reaction_path import bond_change_analysis_definition
    from matrix_smith.definition_io import _symmetry_operations
    from matrix_core import read_sectioned_lines
    definition=bond_change_analysis_definition(definition,atom_symbols=spec['atoms'],
        symmetry_operations=_symmetry_operations(read_sectioned_lines(source/'TS.xyzin')))
    pes=PublicSurface(case)
    original_TS=dict(np.load(source/'TS_full_field.npz'));report=dict(case=case,status='acquiring',plan='field_plan.json',
        source_fields_outside_connected_component=outside,nodes=[],failed=[],new_electronic_jobs=0,
        LAM_DVR_plan_changed=False)
    def save():(folder/'fields.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    for i,row in enumerate(rows):
        s=float(row['arc_A_sqrt_amu']);cache=folder/f'node_{s:+.9f}.npz'
        if cache.exists():
            stored=dict(np.load(cache));report['nodes'].append(dict(arc_A_sqrt_amu=s,file=str(cache.relative_to(ROOT)),zero_point_cm=float(stored['zero_point_cm'])));save();continue
        tic=time.perf_counter();point=np.array(row['xyz_A']);bath=np.array(row['vectors']);frame=np.column_stack([row['tangent'],bath]);w=np.array(row['frequencies_cm']);n=frame.shape[1]
        active=np.array([j for j in range(1,n) if j-1 not in exclude]);nominal=np.r_[abs(original_TS['frequencies_cm'][0]),w]
        if exclude:nominal[1]=1. # Arbitrary scale of the REMOVED coordinate only, not a repaired SAM frequency.
        if s==0.:
            point=original_TS['xyz'];frame=original_TS['vectors'];nominal=original_TS['frequencies_cm']
        node_definition=definition
        provider=Provider(pes,point,nominal,frame,'internal',node_definition,masses=masses)
        try:
            if s==0.:
                # Reacquire in the ACTUAL current runtime analysis chart.
                # A serialized canonical chart cannot stand in for this field.
                ts_cache=folder/'TS_field.npz'
                if ts_cache.exists():packet=dict(np.load(ts_cache))
                else:
                    scans=[acquire_tiered_anharmonic(provider.energy,provider.gradient,provider.hessian,np.zeros(n),
                        reaction_mode=0,primary_modes=range(1,n),steps=h)for h in [.04,.06]]
                    C,Q=[np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/(.06**2-.04**2))for key in ['cubic','quartic']]
                    packet=dict(hessian=scans[0]['reference_hessian'],cubic=C,quartic=Q,
                        **dict(zip(['G','G1','G2','scalar'],native_metric_jet(provider))),
                        xyz=point,frequencies_cm=nominal,vectors=frame)
                    np.savez_compressed(ts_cache,**packet)
                field=intrinsic_restriction(packet,active);calls=dict(provider.packet_calls)
            else:
                def insert(z):
                    full=np.zeros(n);full[active]=z;return full
                scans=[acquire_tiered_anharmonic(lambda z:provider.energy(insert(z)),lambda z:provider.gradient(insert(z))[active],
                    lambda z:provider.hessian(insert(z))[np.ix_(active,active)],np.zeros(len(active)),
                    reaction_mode=0,primary_modes=range(1,len(active)),steps=h) for h in [.04,.06]]
                C,Q=[np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/(.06**2-.04**2))for key in ['cubic','quartic']]
                field=SonicVPT2Input(scans[0]['reference_hessian']/CM_PER_HARTREE,C/CM_PER_HARTREE,Q/CM_PER_HARTREE,
                    *native_metric_jet(provider,active), 'semidiagonal_model');calls=dict(provider.packet_calls)
            ground=anharmonic_zero_point_energy(field);hdc=solve_sonic_hdcpt2(field,temperatures_K=(300.,1000.),partition_model='oscillator')
            freq,M,*_= _modalize_sonic_field(field)
            vectors=roots[:,None]*(provider.L[:,active]@M);vectors/=np.linalg.norm(vectors,axis=0)
            if ground['zero_point_cm']<=0:raise ValueError('nonpositive perturbative SAM vacuum')
            np.savez_compressed(cache,arc=s,xyz=point,electronic_cm=row['electronic_cm'],zero_point_cm=ground['zero_point_cm'],
                frequencies_cm=hdc.harmonic_frequencies_cm,fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm,
                vectors=vectors,vector_frame='frozen source IRC Cartesian frame',tangent=row['tangent'],hessian=field.harmonic_sonic,cubic=field.cubic_sonic,quartic=field.quartic_sonic,
                G=field.metric_sonic,G1=field.metric_first_sonic,G2=field.metric_second_sonic,scalar=field.pseudopotential_cm)
            report['nodes'].append(dict(arc_A_sqrt_amu=s,file=str(cache.relative_to(ROOT)),zero_point_cm=ground['zero_point_cm'],
                harmonic_minimum_cm=float(min(freq)),fundamental_minimum_cm=float(min(hdc.fundamentals_cm)),
                derivative_packets=calls,elapsed_s=time.perf_counter()-tic))
            print(case,'field',i,'/',len(rows),'s',s,'vacuum',ground['zero_point_cm'],'seconds',time.perf_counter()-tic,flush=True)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
            report['failed'].append(dict(arc_A_sqrt_amu=s,reason=str(error)));print(case,'REJECTED FIELD',s,error,flush=True)
        save()
    report.update(status='completed finite acquisition',elapsed_s=time.perf_counter()-started);save();return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=list(SPECS));acquire(p.parse_args().case)
