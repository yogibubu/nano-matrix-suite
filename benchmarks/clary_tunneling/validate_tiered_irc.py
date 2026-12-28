"""H2CO derivative-cost and constant transverse-coupling controls on a laptop.

Full reference = complete cubic plus Hessian-scan quartics (at least one
repeated index). Four-distinct quartics are an explicitly omitted model,
not an acquired complete quartic PES. All path derivatives use one fixed
TS-normal coordinate gauge in each chart. Path points are not treated as
stationary saddles. Canonical flux comparisons concern the finite TS model.
"""
from pathlib import Path
import sys,time,json
from itertools import combinations_with_replacement
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from matrix_gf.tiered_anharmonic import (acquire_tiered_anharmonic,complete_tiered_from_reference,
                                         classify_transverse_variation)
from matrix_smith import read_gic_definition_from_xyzin,evaluate_gic_values
from matrix_kinetics.canonical_sctst import canonical_sctst_flux
from matrix_trinity import TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from formaldehyde_elimination import FormaldehydeSurface,MASSES,REPORT
from reduced_molecular_models import KANG,KBOHR,CM_KCAL,CM_PER_HARTREE,metric_jet,align_eckart
from start_molecular_rates import modes
from qualify_public_pes import gradient,hessian
from smith_cs_path import SmithCsChart,wilson,build_cs_saddle_definition


def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    return value


class FieldProvider:
    def __init__(self,pes,xyz,freq,vectors,kind,definition):
        self.pes=pes;self.xyz=xyz;self.kind=kind;self.zero=pes(xyz);self.cache={};self.packet_calls=Counter()
        roots=np.repeat(np.sqrt(MASSES),3)
        self.L=vectors/roots[:,None]*np.sqrt(KANG/abs(freq))[None,:]
        if kind=='internal':
            self.chart=SmithCsChart(definition,xyz,MASSES)
            self.K=np.linalg.pinv(self.chart.jacobian())@self.L
            self.rigid=self.chart.native_chart.rigid_constraint_rows
        self.definition=definition;self.cartesian_hessian_step=.008

    def geometry(self,z):
        if self.kind=='cartesian':return self.xyz+(self.L@z).reshape(4,3)
        return self.chart.reconstruct(self.chart.q+self.K@z)

    def coordinates(self,xyz):
        point=align_eckart(xyz,self.xyz,MASSES)
        if self.kind=='cartesian':return np.linalg.lstsq(self.L,(point-self.xyz).ravel(),rcond=None)[0]
        return np.linalg.solve(self.K,evaluate_gic_values(self.definition,coordinates_angstrom=point)-self.chart.q)

    def packet(self,z,order):
        key=tuple(np.asarray(z,float));data=self.cache.setdefault(key,{})
        if 'xyz' not in data:
            data['xyz']=self.geometry(np.array(z));data['energy']=(self.pes(data['xyz'])-self.zero)*CM_KCAL
            self.packet_calls['energy']+=1
        x=data['xyz']
        if order>=1 and 'gradient' not in data:
            gx=(4*gradient(lambda v:self.pes(v.reshape(4,3)),x.ravel(),h=.001)-gradient(lambda v:self.pes(v.reshape(4,3)),x.ravel(),h=.002))/3
            if self.kind=='cartesian':A=self.L
            else:
                augmented=np.vstack((wilson(self.definition,x),self.rigid))
                A=np.linalg.solve(augmented,np.vstack((self.K,np.zeros((6,6)))))
            data.update(gx=gx,A=A,gradient=CM_KCAL*A.T@gx);self.packet_calls['gradient']+=1
        if order>=2 and 'hessian' not in data:
            dh_cart=self.cartesian_hessian_step
            H=(4*hessian(self.pes,x,dh_cart)-hessian(self.pes,x,2*dh_cart))/3;A=data['A'];out=A.T@H@A
            if self.kind=='internal':
                dh=2e-4
                bp=np.stack([(wilson(self.definition,x+e.reshape(4,3))-wilson(self.definition,x-e.reshape(4,3)))/(2*dh) for e in np.eye(12)*dh],axis=-1)
                bp=.5*(bp+bp.swapaxes(1,2))
                augmented=np.vstack((wilson(self.definition,x),self.rigid))
                rhs=np.einsum('aij,ib,jc->abc',bp,A,A).reshape(6,36)
                second=-np.linalg.solve(augmented,np.vstack((rhs,np.zeros((6,36))))).reshape(12,6,6)
                out+=np.einsum('i,ijk->jk',data['gx'],second)
            data['hessian']=CM_KCAL*.5*(out+out.T);self.packet_calls['hessian']+=1
        return data

    def energy(self,z):return self.packet(z,0)['energy']
    def gradient(self,z):return self.packet(z,1)['gradient']
    def hessian(self,z):return self.packet(z,2)['hessian']
    def acquire(self,z,step,primary=(),intermediate=()):
        return acquire_tiered_anharmonic(self.energy,self.gradient,self.hessian,z,
            reaction_mode=0,primary_modes=primary,intermediate_modes=intermediate,steps=step)


def arrays(acquired):
    # Missing four-distinct quartics are explicitly zero in every model.
    return np.nan_to_num(acquired['cubic']),np.nan_to_num(acquired['quartic'])


def tensor_groups(C,Q):
    result={}
    for name,order,tensor in [('cubic_two_index',3,C),('cubic_three_distinct',3,C),('quartic_diagonal',4,Q),('quartic_iijj',4,Q)]:
        keys=[k for k in combinations_with_replacement(range(1,6),order)
              if (len(set(k))<=2 if name=='cubic_two_index' else len(set(k))==3 if name=='cubic_three_distinct'
                  else len(set(k))==1 if name=='quartic_diagonal' else sorted(Counter(k).values())==[2,2])]
        result[name]=(keys,np.array([tensor[k] for k in keys]))
    return result


def error_groups(reference,trial):
    return {name:dict(maximum_absolute_cm=float(max(abs(trial[name][1]-values),default=0.)),
                      l2_absolute_cm=float(np.linalg.norm(trial[name][1]-values)))
            for name,(keys,values) in reference.items()}


def observables(provider,acquired,C,Q,metric):
    G,G1,G2,scalar=metric
    field=SonicVPT2Input(acquired['reference_hessian']/CM_PER_HARTREE,C/CM_PER_HARTREE,Q/CM_PER_HARTREE,
                        G,G1,G2,scalar,'semidiagonal_model')
    modal=TransitionStateField.from_trinity(field)
    nf=solve_transition_state_normal_form(modal)
    states=np.vstack((np.zeros((1,5),int),np.eye(5,dtype=int)))
    flux=canonical_sctst_flux(nf,states,action_interval=(-.3,.3),temperatures_K=[100.,300.,600.,1000.])
    ground=[float(transition_state_channel_matrix(nf,I,states)[0,0].real) for I in [-.2,0.,.2]]
    return dict(ground_diagonal_at_actions_cm=ground,actions=[-.2,0.,.2],bath_state_count=6,
                log_finite_canonical_flux=flux['log_flux'].tolist())



def saddle_definition(xyz):
    directory=ROOT/'tmp/pdfs/clary_benchmarks/h2co_build/smith_cs'
    source=directory/'saddle.xyzin'
    if source.exists():return read_gic_definition_from_xyzin(source)
    return build_cs_saddle_definition(xyz,['C','O','H','H'],directory)


def run():
    started=time.perf_counter();pes=FormaldehydeSurface()
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text());xyz=np.array(previous['saddle']['xyz_A'])
    freq,vectors=modes(pes,xyz,MASSES)
    definition=saddle_definition(xyz)
    centers=[dict(branch=0,arc_A_sqrt_amu=0.,xyz_A=xyz.tolist())]+[r for r in previous['path_checks'] if r['arc_A_sqrt_amu'] in [.135,.26,.385,.51]]
    summary=dict(schema='matrix.tiered_irc.validation.v1',molecule='H2CO -> H2+CO',machine='local laptop',
        field_convention='fixed TS normal coordinate gauge, Cs SMITH functions transported; no endpoint C2v restoration',
        numerical_cartesian_derivatives='Richardson gradients .001/.002 A; Richardson Hessians .008/.016 A; electronic-job counts refer to derivative packets, not these PES finite-difference calls',
        reference_coverage='complete cubic and Hessian-scan quartics; four-distinct quartics explicitly zero in all spectral models',
        primary_selection='short pilot +/-0.135; expanded pilot +/-0.135,+/-0.26,+/-0.51; independent expanded-plan holdout +/-0.385',
        thresholds=dict(cubic_absolute_tolerance=10.,quartic_absolute_tolerance=30.,relative_tolerance=.25),
        molecular_rates_qualified=False,charts={})
    archive={};out=REPORT/'tiered_irc_validation.json'
    for kind in ['cartesian','internal']:
        provider=FieldProvider(pes,xyz,freq,vectors,kind,definition);records=[];raw=[]
        for number,center in enumerate(centers):
            z=provider.coordinates(np.array(center['xyz_A']));by_step=[]
            for step in [.04,.06,.08]:
                full=provider.acquire(z,step,primary=range(1,6));C,Q=arrays(full)
                by_step.append((full,C,Q))
                archive[f'{kind}_{number}_{step}_C']=C;archive[f'{kind}_{number}_{step}_Q']=Q
            full=by_step[0][0]
            def extrap(a,b,ha,hb):return (hb*hb*a-ha*ha*b)/(hb*hb-ha*ha)
            C=extrap(by_step[0][1],by_step[1][1],.04,.06)
            Q=extrap(by_step[0][2],by_step[1][2],.04,.06)
            Ccheck=extrap(by_step[1][1],by_step[2][1],.06,.08)
            Qcheck=extrap(by_step[1][2],by_step[2][2],.06,.08)
            archive[f'{kind}_{number}_reference_C']=C;archive[f'{kind}_{number}_reference_Q']=Q
            groups=tensor_groups(C,Q)
            G,G1,G2,scalar=metric_jet(lambda u:provider.geometry(z+u),MASSES,6)
            record=dict(branch=center['branch'],arc_A_sqrt_amu=center['arc_A_sqrt_amu'],coordinates=z.tolist(),
                group_norms={key:dict(l2_cm=float(np.linalg.norm(v)),maximum_cm=float(max(abs(v),default=0.))) for key,(_,v) in groups.items()},
                step_refinement=error_groups(groups,tensor_groups(Ccheck,Qcheck)),
                metric_first_l2_cm=float(KBOHR*np.linalg.norm(G1)),metric_second_l2_cm=float(KBOHR*np.linalg.norm(G2)),
                metric_scalar_cm=float(scalar),full_reference_jobs=full['electronic_jobs'])
            records.append(record);raw.append((z,full,C,Q,(G,G1,G2,scalar)))
            print(kind,center['branch'],center['arc_A_sqrt_amu'],record['group_norms']['cubic_three_distinct'],flush=True)
        control=[(C,Q) for row,(_,a,C,Q,g) in zip(records,raw) if row['arc_A_sqrt_amu']==.135]
        plan=classify_transverse_variation(raw[0][2],raw[0][3],control,reaction_mode=0,**summary['thresholds'])
        expanded=classify_transverse_variation(raw[0][2],raw[0][3],
            [(C,Q) for row,(_,a,C,Q,g) in zip(records,raw) if row['arc_A_sqrt_amu'] in [.135,.26,.51]],
            reaction_mode=0,**summary['thresholds'])
        basegroups=tensor_groups(raw[0][2],raw[0][3]);held=[]
        for row,(z,full,C,Q,metric) in zip(records,raw):
            if row['branch']==0:continue
            acquired=provider.acquire(z,.04,primary=plan['primary_modes'],intermediate=plan['intermediate_modes'])
            c,q=complete_tiered_from_reference(acquired,raw[0][2],raw[0][3])
            gradient_only=provider.acquire(z,.04,intermediate=range(1,6))
            cg,qg=complete_tiered_from_reference(gradient_only,raw[0][2],raw[0][3])
            acquired_expanded=provider.acquire(z,.04,primary=expanded['primary_modes'],intermediate=expanded['intermediate_modes'])
            ce,qe=complete_tiered_from_reference(acquired_expanded,raw[0][2],raw[0][3])
            held.append(dict(branch=row['branch'],arc=row['arc_A_sqrt_amu'],training_point=row['arc_A_sqrt_amu']==.135,
                full_constant_error=error_groups(tensor_groups(C,Q),basegroups),
                gradient_class_constant_completion_error=error_groups(tensor_groups(C,Q),tensor_groups(cg,qg)),
                tiered_constant_completion_error=error_groups(tensor_groups(C,Q),tensor_groups(c,q)),
                tiered_jobs=acquired['electronic_jobs'],
                expanded_plan_holdout=row['arc_A_sqrt_amu']==.385,
                expanded_plan_error=error_groups(tensor_groups(C,Q),tensor_groups(ce,qe)),
                expanded_jobs=acquired_expanded['electronic_jobs']))
        z,full,C,Q,metric=raw[0]
        def check_extrap(order):
            a=archive[f'{kind}_0_0.06_{order}'];b=archive[f'{kind}_0_0.08_{order}']
            return (.08**2*a-.06**2*b)/(.08**2-.06**2)
        step_check=observables(provider,full,check_extrap('C'),check_extrap('Q'),metric)
        gradient_all=provider.acquire(z,.04,intermediate=range(1,6));c,q=arrays(gradient_all)
        no_three=C.copy()
        for key in np.ndindex(C.shape):
            if 0 not in key and len(set(key))==3:no_three[key]=0.
        models={}
        for name,cmodel,qmodel in [('reference',C,Q),('omit_transverse_three_distinct',no_three,Q),('gradient_only_unknown_zero',c,q),('gradient_plus_reference_quartic',c,Q)]:
            try:models[name]=observables(provider,full,cmodel,qmodel,metric)
            except (ValueError,KeyError,FloatingPointError) as exc:models[name]=dict(rejected=True,reason=str(exc))
        item=dict(plan=plan,expanded_plan=expanded,points=records,held_out_comparisons=held,ts_model_observables=models,
            ts_independent_step_observables=step_check,
            provider_packet_counts=dict(provider.packet_calls),
            calibration_cost='25 unique Hessian packets at TS for the two-step extrapolated baseline; 37 including independent third-step convergence; full held-out references are validation expense, not production savings',
            untested_transfer='other quartic families and fixed-reference screening do not certify the complete effective Hamiltonian')
        summary['charts'][kind]=item;out.write_text(json.dumps(serial(summary),indent=2)+'\n')
    summary['elapsed_s']=time.perf_counter()-started
    out.write_text(json.dumps(serial(summary),indent=2)+'\n');np.savez_compressed(REPORT/'tiered_irc_fields.npz',**archive)
    return summary

if __name__=='__main__':run()
