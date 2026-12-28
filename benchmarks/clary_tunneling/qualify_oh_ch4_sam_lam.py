"""Finite SAM--torsion separation check on the existing 25-angle DVR plan.

The TS uses the existing angular plan; the one bottleneck geometry uses the
additional 25 angles explicitly approved by the user. Local derivative packets
never extend either angular grid. No rate is rescaled and no dense-grid PES
sampling is performed.
"""
import argparse,json,time,hashlib
from dataclasses import replace
import numpy as np
from complete_reference_lam_paths import ROOT,DIRECTORY,SPECS,PublicSurface
from qualify_pas_hch4 import Provider,CM_PER_HARTREE,native_metric_jet
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_gf import acquire_tiered_anharmonic
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_smith.reaction_path import bond_change_analysis_definition
from matrix_smith.definition_io import _symmetry_operations
from matrix_core import read_sectioned_lines
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from h_ch4_internal_path import rigid_basis


def rotate(xyz,phi):
    axis=xyz[0]-xyz[1];axis/=np.linalg.norm(axis);delta=xyz[5:]-xyz[1]
    out=xyz.copy();out[5:]=xyz[1]+delta*np.cos(phi)+np.cross(axis,delta)*np.sin(phi)+(delta@axis)[:,None]*axis*(1-np.cos(phi));return out


def run(anharmonic=False,arc=0.):
    case='OH_CH4';folder=DIRECTORY/case;out=ROOT/'docs/reports/oh_ch4_improvement_audit_20261025';out.mkdir(exist_ok=True)
    prefix='bottleneck_' if arc else ''
    target=out/(prefix+('sam_lam_anharmonic_profile.json' if anharmonic else 'sam_lam_profile.json'));start=time.perf_counter();spec=SPECS[case];pes=PublicSurface(case)
    data=dict(np.load(folder/'TS_full_field.npz'));m=np.array(spec['masses']);roots=np.repeat(np.sqrt(m),3)
    if arc:
        path=json.loads((folder/'path.json').read_text());row=next(r for r in path['points']+path['rejected_fields']if r['arc_A_sqrt_amu']==arc)
        data['xyz']=np.array(row['xyz_A']);data['vectors']=np.column_stack([row['tangent'],row['vectors']]);data['frequencies_cm']=np.r_[data['frequencies_cm'][0],row['frequencies_cm']]
    xyz=data['xyz'];reference=data['vectors'][:,2:];reaction=data['vectors'][:,0]/roots
    definition=read_gic_definition_from_xyzin(folder/'TS.xyzin');definition=bond_change_analysis_definition(definition,atom_symbols=spec['atoms'],symmetry_operations=_symmetry_operations(read_sectioned_lines(folder/'TS.xyzin')))
    plan=json.loads((folder/'TS_torsion_plan.json').read_text());angles=plan['angles_rad']
    field_plan=dict(schema='matrix.oh_ch4.sam_lam_finite_fields.v2',IRC_arc_A_sqrt_amu=arc,angles_rad=angles,field_anchor_budget=25,source_DVR_plan_unchanged=True,extra_DVR_observations=25 if arc else 0,derivative_steps=[.04,.06],coverage='full cubic and paired quartics acquired in local harmonic SAM modes',reference='frozen IRC geometry, no relaxation',new_QM_jobs=0,approval='User explicitly approved 25 angles at s=-0.15 on 2026-10-25' if arc else 'Existing TS plan',held_out_indices=plan['held_out_indices'],max_error_cm=10.,adaptive_extra_samples=False)
    if anharmonic:(out/(prefix+'sam_lam_field_plan.json')).write_text(json.dumps(field_plan,indent=2)+'\n')
    existing=np.load(folder/'TS_torsion_DVR.npz');output=dict(schema='matrix.oh_ch4.sam_lam_profile.v2',IRC_arc_A_sqrt_amu=arc,
        source_plan_sha256=hashlib.sha256((folder/'TS_torsion_plan.json').read_bytes()).hexdigest(),
        field_anchor_budget=len(angles),chart_reference_policy='local periodic branch at each angular anchor; frozen primitive identities and GIC coefficients',existing_DVR_angles_only=not bool(arc),extra_DVR_observations=25 if arc else 0,new_QM_jobs=0,rows=[],failures=[],production_rates_modified=False)
    previous=json.loads(target.read_text()) if target.exists() else {}
    cache_rows={r['angle_rad']:r for r in previous.get('rows',[])if (not anharmonic or 'anharmonic_ground' in r) and r.get('local_periodic_reference',False) and r.get('torsional_inertia_amu_A2',0)>0}
    for j,phi in enumerate(angles):
        if phi in cache_rows:
            output['rows'].append(cache_rows[phi]);continue
        x=rotate(xyz,phi);dh=1e-5
        # Transport the source frame by the actual finite torsion geometry map.
        J=np.column_stack([((rotate(xyz+dh*e.reshape(xyz.shape),phi)-rotate(xyz-dh*e.reshape(xyz.shape),phi))/(2*dh)).ravel()for e in np.eye(xyz.size)])
        r=roots*(J@reaction);t=roots*((rotate(xyz,phi+dh)-rotate(xyz,phi-dh))/(2*dh)).ravel()
        rigid=np.linalg.qr(rigid_basis(x,m),mode='reduced')[0];q=np.linalg.qr(np.column_stack([rigid,r,t]),mode='reduced')[0]
        projected=roots[:,None]*(J@(reference/roots[:,None]));projected-=q@(q.T@projected)
        U,s,V=np.linalg.svd(projected,full_matrices=False);bath=U@V
        act=np.column_stack([r,t]);act-=rigid@(rigid.T@act);act=np.linalg.qr(act,mode='reduced')[0]
        local_definition=replace(definition,reference_coordinates_angstrom=tuple(tuple(float(v) for v in row)for row in x))
        frame=np.column_stack([act,bath]);provider=Provider(pes,x,abs(data['frequencies_cm']),frame,'internal',local_definition,masses=m)
        try:
            provider.chart=build_eckart_constrained_gic_chart(local_definition,x,m,tolerance=2e-12,max_iterations=64)
            h=provider.hessian(np.zeros(15))[2:,2:]/CM_PER_HARTREE
            metric=roots[:,None]*provider.jacobian(np.zeros(15))[:,2:];cov=metric.T@metric
            w,M=np.linalg.eigh(cov);inv=(M/np.sqrt(w))@M.T;ev=np.linalg.eigvalsh(inv@h@inv)
            # provider units are Angstrom; the mass metric is converted to bohr.
            frequencies=np.sign(ev)*np.sqrt(abs(ev))*.529177210903*HESSIAN_EIGENVALUE_TO_CM
            grad=provider.gradient(np.zeros(15))[2:];force=float(np.linalg.norm(grad))
            row=dict(local_periodic_reference=True,angle_rad=phi,potential_cm=(pes(x)-pes(xyz))*349.755088066,frequencies_cm=frequencies.tolist(),
                harmonic_SAM_ZPE_cm=float(frequencies.sum()/2),minimum_frame_singular_value=float(min(s)),torsional_inertia_amu_A2=float(np.dot(t,t)-(t@rigid@rigid.T@t)),
                SAM_gradient_norm_cm_per_dimensionless=force,stable=bool(min(ev)>0))
            row['quadratic_SAM_relaxation_lowering_cm']=float(.5*grad@np.linalg.solve(h*CM_PER_HARTREE,grad))
            if anharmonic:
                active=np.arange(2,15);n=len(active);metric=native_metric_jet(provider,active)
                probe=SonicVPT2Input(h,np.zeros((n,)*3),np.zeros((n,)*4),*metric,'semidiagonal_model')
                ww,M,*_=_modalize_sonic_field(probe);gamma=np.sqrt(ww*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM;L=M/gamma;inv=np.linalg.inv(L)
                def insert(z):full=np.zeros(15);full[active]=L@z;return full
                scans=[acquire_tiered_anharmonic(lambda z:provider.energy(insert(z)),lambda z:L.T@provider.gradient(insert(z))[active],lambda z:L.T@provider.hessian(insert(z))[np.ix_(active,active)]@L,np.zeros(n),reaction_mode=0,primary_modes=range(1,n),steps=hh) for hh in [.04,.06]]
                C,Q=[np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/(.06**2-.04**2))for key in ['cubic','quartic']]
                g,g1,g2,scalar=metric
                g=inv@g@inv.T;g1=np.einsum('ia,jb,abc,ck->ijk',inv,inv,g1,L,optimize=True);g2=np.einsum('ia,jb,abcd,ck,dl->ijkl',inv,inv,g2,L,L,optimize=True)
                field=SonicVPT2Input(scans[0]['reference_hessian']/CM_PER_HARTREE,C/CM_PER_HARTREE,Q/CM_PER_HARTREE,g,g1,g2,scalar,'semidiagonal_model')
                ground=anharmonic_zero_point_energy(field);row['anharmonic_ground']=ground
                record=out/f'{prefix}SAM_torsion_localref_{j:02d}.npz';np.savez_compressed(record,hessian=field.harmonic_sonic,cubic=field.cubic_sonic,quartic=field.quartic_sonic,G=g,G1=g1,G2=g2,scalar=scalar)
                row['field_file']=str(record.relative_to(ROOT))
            output['rows'].append(row);print(j,phi,'stable',row['stable'],'ZPE',row['harmonic_SAM_ZPE_cm'],'force',force,flush=True)
        except (ValueError,np.linalg.LinAlgError)as e:output['failures'].append(dict(angle_rad=phi,reason=str(e)))
        target.write_text(json.dumps(output,indent=2)+'\n')
    if len(output['rows'])==len(angles):
        z=np.array([r['harmonic_SAM_ZPE_cm']for r in output['rows']]);v=np.array([r['potential_cm']for r in output['rows']]);stored=existing['potential_samples_cm']
        output.update(harmonic_SAM_ZPE_range_cm=float(np.ptp(z)),maximum_frozen_torsion_potential_replay_error_cm=float(max(abs(v-stored))) if not arc else None,
            conclusion='Conditional field diagnostic; local periodic branch. Quadratic force-relaxation estimate is recorded independently, without moving observation geometries.')
    if anharmonic and len(output['rows'])==len(angles):
        values=np.array([r['anharmonic_ground']['zero_point_cm'] for r in output['rows']]);output['anharmonic_SAM_ZPE_range_cm']=float(np.ptp(values))
    output['elapsed_s']=time.perf_counter()-start;target.write_text(json.dumps(output,indent=2)+'\n');return output

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--anharmonic',action='store_true');parser.add_argument('--arc',type=float,choices=[0.,-.15],default=0.);args=parser.parse_args();run(args.anharmonic,args.arc)
