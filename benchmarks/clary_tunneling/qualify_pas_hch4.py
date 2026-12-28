"""Laptop P/A/S controls on the unchanged CBE2009 H + methane PES.

The automatic SMITH C3v saddle functions are retained along the IRC.
The earlier bond-adapted valence calculation is archived separately.
No negative transverse eigenvalue is clipped. Path points use constrained
transverse VPT2, not a saddle normal form. Index 0 is always the reactive primary.
"""
from pathlib import Path
import sys,json,time
from collections import Counter
from itertools import combinations,permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from qualify_public_pes import Surface,MASS_H,hessian,gradient,BOHR_ANG
from start_molecular_rates import modes
from h_ch4_internal_path import valence_chart
from reduced_molecular_models import KANG,CM_KCAL,CM_PER_HARTREE,align_eckart
from matrix_smith import (write_reaction_path_build_sections_from_cartesian,build_eckart_constrained_gic_chart,build_gic_b_matrix)
from matrix_gf import acquire_tiered_anharmonic,acquire_energy_semidiagonal_quartics,pas_coverage_projection
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
REPORT=ROOT/'docs/reports/clary_applications_20261024'
OUTPUT=REPORT/'pas_hch4_qualification.json'
ARCHIVE=REPORT/'pas_hch4_fields.npz'
MASSES=np.array([MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H])


def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x


class Provider:
    """Derivative packets measured in each declared dimensionless chart.

    Cartesian derivative packets are transformed with the inverse GIC jet,
    including the nonstationary gradient-times-curvature Hessian term.
    Counts refer to packets, not electronic-structure wall times.
    """
    def __init__(self,pes,xyz,freq,vectors,kind,definition=None,*,masses=None):
        self.pes=pes;self.xyz=np.asarray(xyz);self.kind=kind;self.n=len(freq)
        self.masses=MASSES if masses is None else np.asarray(masses,float)
        if self.masses.shape!=(len(self.xyz),) or np.any(self.masses<=0):
            raise ValueError('positive atomic masses matching the geometry required')
        self.cache={};self.packet_calls=Counter();self.zero=pes(xyz)
        self.L=vectors/np.repeat(np.sqrt(self.masses),3)[:,None]*np.sqrt(KANG/abs(freq))[None,:]
        self.definition=definition
        if kind=='internal' and definition is not None:
            self.chart=build_eckart_constrained_gic_chart(definition,xyz,self.masses,tolerance=2e-12)
            self.B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)
            self.K=self.B@self.L
        elif kind=='internal':
            self.chart=valence_chart(xyz)
            from scipy.linalg import null_space
            from h_ch4_internal_path import rigid_basis
            roots=np.repeat(np.sqrt(self.masses),3)
            frame=null_space(rigid_basis(xyz,self.masses).T)
            horizontal=frame@(frame.T@(roots[:,None]*self.chart.jacobian()))
            self.K=np.linalg.solve(horizontal.T@horizontal,horizontal.T@(roots[:,None]*self.L))

    def geometry(self,z):
        if self.kind=='cartesian':return self.xyz+(self.L@z).reshape(self.xyz.shape)
        if self.definition is not None:return self.chart.geometry_at_displacement_angstrom(self.K@z)
        return align_eckart(self.chart.reconstruct(self.chart.q+self.K@z),self.xyz,self.masses)

    def raw_energy(self,z):return (self.pes(self.geometry(z))-self.zero)*CM_KCAL

    def jacobian(self,z):
        if self.kind=='cartesian':return self.L
        x=self.geometry(z)
        B=np.asarray(build_gic_b_matrix(self.definition,coordinates_angstrom=x).rows)
        return np.linalg.solve(np.vstack((B,self.chart.rigid_constraint_rows)),np.vstack((self.K,np.zeros((6,self.n)))))

    def packet(self,z,order):
        z=np.asarray(z,float);entry=self.cache.setdefault(tuple(z),{})
        if 'energy' not in entry:
            entry['xyz']=self.geometry(z);entry['energy']=(self.pes(entry['xyz'])-self.zero)*CM_KCAL
            self.packet_calls['energy']+=1
        x=entry['xyz']
        if order>=1 and 'gradient' not in entry:
            gx=(4*gradient(lambda t:self.pes(t.reshape(x.shape)),x.ravel(),h=.001)
                -gradient(lambda t:self.pes(t.reshape(x.shape)),x.ravel(),h=.002))/3
            A=self.jacobian(z);entry.update(gx=gx,A=A,gradient=CM_KCAL*A.T@gx)
            self.packet_calls['gradient']+=1
        if order>=2 and 'hessian' not in entry:
            H=(4*hessian(self.pes,x,.004)-hessian(self.pes,x,.008))/3
            A=entry['A'];out=A.T@H@A
            if self.kind=='internal':
                dh=2e-4
                Bp=np.stack([(np.asarray(build_gic_b_matrix(self.definition,coordinates_angstrom=x+e.reshape(x.shape)).rows)
                    -np.asarray(build_gic_b_matrix(self.definition,coordinates_angstrom=x-e.reshape(x.shape)).rows))/(2*dh)
                    for e in np.eye(x.size)*dh],axis=-1)
                Bp=.5*(Bp+Bp.swapaxes(1,2))
                B=np.asarray(build_gic_b_matrix(self.definition,coordinates_angstrom=x).rows)
                rhs=np.einsum('aij,ib,jc->abc',Bp,A,A).reshape(self.n,-1)
                second=-np.linalg.solve(np.vstack((B,self.chart.rigid_constraint_rows)),
                    np.vstack((rhs,np.zeros((6,self.n*self.n))))).reshape(x.size,self.n,self.n)
                out+=np.einsum('i,ijk->jk',entry['gx'],second)
            entry['hessian']=CM_KCAL*(out+out.T)/2
            self.packet_calls['hessian']+=1
        return entry
    def energy(self,z):return self.packet(z,0)['energy']
    def gradient(self,z):return self.packet(z,1)['gradient']
    def hessian(self,z):return self.packet(z,2)['hessian']
    def acquire(self,z,h,primary=()):
        return acquire_tiered_anharmonic(self.energy,self.gradient,self.hessian,z,
            reaction_mode=0,primary_modes=primary,steps=h)


def actual_acquisition(provider,primary,auxiliary):
    n=provider.n;z=np.zeros(n);start=time.perf_counter();before=provider.packet_calls.copy()
    scans=[provider.acquire(z,h,primary) for h in [.04,.06]]
    tensors={name:np.where(scans[0][name+'_observed'],
        (.06**2*scans[0][name]-.04**2*scans[1][name])/(.06**2-.04**2),np.nan)
        for name in ['cubic','quartic']}
    masks={name:scans[0][name+'_observed'].copy() for name in tensors}
    def fill(name,key,value):
        if not masks[name][key]:
            for index in set(permutations(key)):tensors[name][index]=value;masks[name][index]=True
    for a in auxiliary:
        e=np.eye(n)[a];g0=provider.gradient(z);e0=provider.energy(z);C=[];Q=[];D=[]
        for h in [.06,.12]:
            gm2,gm,gp,gp2=[provider.gradient(z+t*h*e) for t in [-2,-1,1,2]]
            em2,em,ep,ep2=[provider.energy(z+t*h*e) for t in [-2,-1,1,2]]
            C.append((-gp2+16*gp-30*g0+16*gm-gm2)/(12*h*h))
            Q.append((gp2-2*gp+2*gm-gm2)/(2*h**3))
            D.append((ep2-4*ep+6*e0-4*em+em2)/h**4)
        for i in range(n):
            fill('cubic',(i,a,a),(16*C[0][i]-C[1][i])/15)
            if i!=a:fill('quartic',(i,a,a,a),(4*Q[0][i]-Q[1][i])/3)
        fill('quartic',(a,)*4,(4*D[0]-D[1])/3)
    pairs=list(combinations(auxiliary,2))
    if pairs:
        q1,q2=[acquire_energy_semidiagonal_quartics(provider.energy,z,pairs,steps=h) for h in [.09,.12]]
        mixed=(.12**2*q1['quartic']-.09**2*q2['quartic'])/(.12**2-.09**2)
        for a,b in pairs:fill('quartic',(a,a,b,b),mixed[a,a,b,b])
    return dict(**tensors,hessian=scans[0]['reference_hessian'],
        packet_counts=dict(provider.packet_calls-before),elapsed_s=time.perf_counter()-start)


def smith_definition(xyz):
    directory=ROOT/'tmp/pdfs/clary_benchmarks/hch4_pas';directory.mkdir(parents=True,exist_ok=True)
    source=directory/'automatic.xyz';target=directory/'automatic.xyzin'
    source.write_text('6\nCommon C3v reaction channel\n'+'\n'.join(a+' '+' '.join(map(str,row)) for a,row in zip(['H','C','H','H','H','H'],xyz))+'\n')
    return write_reaction_path_build_sections_from_cartesian(source,target,symmetry_group='C3v')


def smith_transverse_modes(pes,xyz,definition):
    from scipy.linalg import null_space
    from h_ch4_internal_path import rigid_basis
    roots=np.repeat(np.sqrt(MASSES),3);frame=null_space(rigid_basis(xyz,MASSES).T)
    provider=Provider(pes,xyz,np.ones(12),frame,'internal',definition)
    z=np.zeros(12);H=provider.hessian(z);A=provider.jacobian(z)
    g=provider.gradient(z);cov=(roots[:,None]*A).T@(roots[:,None]*A)
    w,u=np.linalg.eigh(cov);invroot=(u/np.sqrt(w))@u.T
    tangent=invroot@g;tangent/=np.linalg.norm(tangent);U=null_space(tangent[None,:])
    eig,vec=np.linalg.eigh(U.T@invroot@H@invroot@U)
    freq=np.sign(eig)*np.sqrt(abs(eig)*BOHR_ANG**2/CM_PER_HARTREE)*5140.4871437158
    return dict(frequencies_cm=freq,mass_weighted_vectors=roots[:,None]*A@invroot@U@vec)


def native_metric_jet(provider,active=None,step=.015):
    """Delegate the established intrinsic metric to the shared GF owner."""
    from matrix_gf.local_lam import conditional_metric_jet
    active=list(range(provider.n)) if active is None else list(active)
    def jacobian(point):
        z=np.zeros(provider.n);z[active]=point
        return provider.jacobian(z)[:,active]
    return conditional_metric_jet(jacobian,provider.masses,len(active),step=step,
        coordinate_dependent=provider.kind=='internal')


def run():
    start=time.perf_counter();pes=Surface('ch52008')
    json.loads((REPORT/'h_ch4_molecular_rates_internal.json').read_text())
    saddle=np.array(json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']['xyz_A'])
    freq,vec=modes(pes,saddle,MASSES);definition=smith_definition(saddle);archive={}
    record=dict(schema='matrix.pas_hch4.v1',machine='local laptop',surface='CBE2009 POTLIB ch52008',
        surface_doi='10.1063/1.3132223',hierarchy_doi='10.1021/acs.jctc.5c02123',
        symmetry='common C3v saddle and symmetric physical IRC; no restoration of Td reactant symmetry',
        chart='automatic SMITH ESALC-I, frozen C3v saddle coordinate functions; local Eckart recentering',
        derivative_backend='Richardson Cartesian gradients .001/.002 A; Hessians .004/.008 A; inverse GIC jet including gradient curvature; analytic inverse-constraint Jacobian for kinetic metric',
        automatic_ESALC_I=True,automatic_SMITH_rank=definition.rank,
        scope='paired quartic model; four-distinct quartics explicitly zero, relevance to resonances not yet certified',
        tolerances=dict(path_zpe_cm=10.,relative_rate=.05),charts={},status='running')
    def save():OUTPUT.write_text(json.dumps(serial(record),indent=2)+'\n');np.savez_compressed(ARCHIVE,**archive)
    points=[dict(branch=0,arc_A_sqrt_amu=0.,xyz_A=saddle)]
    # Points at .26/.51 are pilots; .385 is an independent archived dense-output IRC point below.
    from h_ch4_internal_path import adaptive_irc
    roots=np.repeat(np.sqrt(MASSES),3)
    for sign in [-1,1]:
        sol,_=adaptive_irc(pes,saddle,MASSES,vec[:,0],sign,length=.52)
        for arc in [.26,.385,.51]:
            points.append(dict(branch=sign,arc_A_sqrt_amu=sign*arc,xyz_A=(sol.sol(arc)/roots).reshape(6,3)))
    record['path_points']=points;save()
    for kind in ['internal','cartesian']:
        controls=[];last=vec[:,1:];last_branch=0
        for i,row in enumerate(points):
            x=np.array(row['xyz_A']);arc=abs(row['arc_A_sqrt_amu'])
            if i==0:f=freq.copy();v=vec.copy();overlap=np.ones(11)
            else:
                if row['branch']!=last_branch:last=vec[:,1:]
                g=gradient(lambda y:pes(y.reshape(6,3)),x.ravel(),h=2e-5)/roots;g/=np.linalg.norm(g)
                if kind=='internal':
                    result=smith_transverse_modes(pes,x,definition);w=result['frequencies_cm'];u=result['mass_weighted_vectors']
                else:w,u=modes(pes,x,MASSES,tangent=g,step=2e-4)
                order=linear_sum_assignment(-abs(last.T@u))[1];w=w[order];u=u[:,order]
                overlap=np.sum(last*u,axis=0);u*=np.where(overlap<0,-1.,1.)[None,:]
                last=u;last_branch=row['branch'];f=np.r_[freq[0],w];v=np.column_stack((g,u))
            if min(f[1:])<=0:
                record['charts'][kind]=dict(status='rejected negative transverse frequency',arc=row['arc_A_sqrt_amu'],frequencies_cm=f)
                save();break
            provider=Provider(pes,x,f,v,kind,definition if kind=='internal' else None);z=np.zeros(12);scans=[]
            for h in [.04,.06,.08]:
                scans.append(provider.acquire(z,h,primary=range(1,12)))
            def extrap(name,a,b,ha,hb):return np.nan_to_num((hb*hb*scans[a][name]-ha*ha*scans[b][name])/(hb*hb-ha*ha))
            C=extrap('cubic',0,1,.04,.06);Q=extrap('quartic',0,1,.04,.06)
            Ccheck=extrap('cubic',1,2,.06,.08);Qcheck=extrap('quartic',1,2,.06,.08)
            H=scans[0]['reference_hessian'];metric=native_metric_jet(provider,range(1,12))
            def energy(c,q,H=H,metric=metric):
                return anharmonic_zero_point_energy(SonicVPT2Input(H[1:,1:]/CM_PER_HARTREE,
                    c[1:,1:,1:]/CM_PER_HARTREE,q[1:,1:,1:,1:]/CM_PER_HARTREE,*metric,'semidiagonal_model'))['zero_point_cm']
            ref=energy(C,Q)
            controls.append(dict(index=i,row=row,f=f,v=v,H=H,C=C,Q=Q,energy=energy,reference=ref,
                reference_step_change_cm=energy(Ccheck,Qcheck)-ref,minimum_mode_overlap=float(min(abs(overlap)))))
            for key,value in [('H',H),('C',C),('Q',Q),('frequencies',f),('vectors',v)]:archive[f'{kind}_{i}_{key}']=value
            for key,value in zip(['G','G1','G2','scalar'],metric):archive[f'{kind}_{i}_transverse_{key}']=value
            print(kind,i,'reference ZPE',ref,'step',controls[-1]['reference_step_change_cm'],flush=True);save()
        else:
            candidates=[]
            # Do not split E doublets by arbitrary eigenvector orientation.
            groups=[]
            for mode in range(1,12):
                group=next((s for s in groups if abs(freq[mode]-freq[s[0]])<.05),None)
                if group is None:groups.append([mode])
                else:group.append(mode)
            for count in [0,1,2]:
                for chosen in combinations(range(1,12),count):
                    if any(set(chosen)&set(g) and not set(g)<=set(chosen) for g in groups):continue
                    auxiliary=sorted(set(range(1,12))-set(chosen));errors=[]
                    for c in controls:
                        if abs(c['row']['arc_A_sqrt_amu'])==.385:continue
                        m=pas_coverage_projection(c['C'],c['Q'],reaction_mode=0,primary_modes=chosen,auxiliary_modes=auxiliary)
                        errors.append(c['energy'](m['cubic'],m['quartic'])-c['reference'])
                    candidates.append(dict(primary_transverse_modes=chosen,auxiliary_modes=auxiliary,pilot_maximum_error_cm=max(abs(np.array(errors)))))
                if any(c['pilot_maximum_error_cm']<=10 for c in candidates):break
            passing=[c for c in candidates if c['pilot_maximum_error_cm']<=10]
            selected=min(passing,key=lambda c:(len(c['primary_transverse_modes']),c['pilot_maximum_error_cm'])) if passing else min(candidates,key=lambda c:c['pilot_maximum_error_cm'])
            rows=[]
            for c in controls:
                provider=Provider(pes,np.array(c['row']['xyz_A']),c['f'],c['v'],kind,definition if kind=='internal' else None)
                acquired=actual_acquisition(provider,selected['primary_transverse_modes'],selected['auxiliary_modes'])
                aC=np.nan_to_num(acquired['cubic']);aQ=np.nan_to_num(acquired['quartic']);actual=c['energy'](aC,aQ)
                archive[f'{kind}_{c["index"]}_acquired_C']=aC;archive[f'{kind}_{c["index"]}_acquired_Q']=aQ
                rows.append(dict(index=c['index'],arc=c['row']['arc_A_sqrt_amu'],independent_holdout=abs(c['row']['arc_A_sqrt_amu'])==.385,
                    reference_zero_point_cm=c['reference'],actual_zero_point_cm=actual,difference_cm=actual-c['reference'],
                    reference_step_change_cm=c['reference_step_change_cm'],minimum_mode_overlap=c['minimum_mode_overlap'],
                    packet_counts=acquired['packet_counts'],elapsed_s=acquired['elapsed_s'],minimum_transverse_frequency_cm=min(c['f'][1:])))
                print(kind,c['index'],'actual difference',actual-c['reference'],flush=True)
            record['charts'][kind]=dict(primary_modes_total=[0,*selected['primary_transverse_modes']],
                auxiliary_modes=selected['auxiliary_modes'],candidates=candidates,points=rows,
                degeneracy_groups=groups,pilot_passed=bool(passing),
                actual_holdout_passed=max(abs(r['difference_cm']) for r in rows if r['independent_holdout'])<=10.)
            save()
    record.update(status='path acquisition completed; rate qualification pending',elapsed_s=time.perf_counter()-start);save()
    return record

if __name__=='__main__':run()
