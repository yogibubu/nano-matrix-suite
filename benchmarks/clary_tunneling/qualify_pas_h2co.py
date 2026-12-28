"""PAS screening, real acquisitions, independent IRC controls and model rates.

Local laptop only. Uses the same public WHB2017 PES and common Cs chart.
No stationary normal form is evaluated at a nonstationary IRC point.
"""
import argparse,json,time
from itertools import combinations,product
import numpy as np
from validate_tiered_irc import (ROOT as ROOT,REPORT,MASSES,FormaldehydeSurface,modes,
    align_eckart,FieldProvider,saddle_definition,metric_jet,serial,
    SonicVPT2Input,TransitionStateField,solve_transition_state_normal_form,
    transition_state_channel_matrix,CM_PER_HARTREE,CM_KCAL)
from matrix_gf import (screen_pas_modes,pas_coverage_projection,classify_anharmonic_modes,
                       transverse_tier_model as transverse_tier_model,acquire_energy_semidiagonal_quartics)
from matrix_kinetics.canonical_sctst import canonical_sctst_flux
from matrix_kinetics.rates import C_CM_S as C_CM_S,HC_OVER_KB_CM_K as HC_OVER_KB_CM_K
from start_molecular_rates import logrot as logrot,logvib as logvib
from reduced_molecular_models import KANG

OUTPUT=REPORT/'pas_h2co_qualification.json'
ARCHIVE=REPORT/'pas_h2co_acquired_fields.npz'


def save(record):OUTPUT.write_text(json.dumps(serial(record),indent=2)+'\n')


def normal_form(H,C,Q,metric,barrier=0.,window=100.):
    G,G1,G2,scalar=metric
    field=SonicVPT2Input(H/CM_PER_HARTREE,C/CM_PER_HARTREE,Q/CM_PER_HARTREE,G,G1,G2,scalar,'semidiagonal_model')
    return solve_transition_state_normal_form(TransitionStateField.from_trinity(field,barrier_energy_cm=barrier),resonance_window_cm=window)


def states(maximum):
    return np.array([s for s in product(range(maximum+1),repeat=5) if sum(s)<=maximum],int)


def acquire(provider,z,primary,auxiliary):
    """Two Hessian steps, six gradient packets/A and mixed energy pairs."""
    before=dict(provider.packet_calls);tic=time.perf_counter()
    hscans=[provider.acquire(z,h,primary=primary) for h in [.04,.06]]
    result={name:np.where(hscans[0][name+'_observed'],
        (.06**2*hscans[0][name]-.04**2*hscans[1][name])/(.06**2-.04**2),np.nan)
            for name in ['cubic','quartic']}
    masks={name:hscans[0][name+'_observed'].copy() for name in result}
    def fill(name,key,value):
        from itertools import permutations
        if not masks[name][key]:
            for index in set(permutations(key)):result[name][index]=value;masks[name][index]=True
    for a in auxiliary:
        e=np.eye(6)[a];g0=provider.gradient(z);E0=provider.energy(z);C=[];Q=[];diag=[]
        for h in [.06,.12]:
            gm2,gm,gp,gp2=[provider.gradient(z+t*h*e) for t in [-2,-1,1,2]]
            em2,em,ep,ep2=[provider.energy(z+t*h*e) for t in [-2,-1,1,2]]
            C.append((-gp2+16*gp-30*g0+16*gm-gm2)/(12*h*h))
            Q.append((gp2-2*gp+2*gm-gm2)/(2*h**3))
            diag.append((ep2-4*ep+6*E0-4*em+em2)/h**4)
        for i in range(6):
            fill('cubic',(i,a,a),(16*C[0][i]-C[1][i])/15)
            if i!=a:fill('quartic',(i,a,a,a),(4*Q[0][i]-Q[1][i])/3)
        fill('quartic',(a,a,a,a),(4*diag[0]-diag[1])/3)
    pairs=list(combinations(auxiliary,2))
    if pairs:
        q1,q2=[acquire_energy_semidiagonal_quartics(provider.energy,z,pairs,steps=h) for h in [.09,.12]]
        mixed=(.12**2*q1['quartic']-.09**2*q2['quartic'])/(.12**2-.09**2)
        for a,b in pairs:fill('quartic',(a,a,b,b),mixed[a,a,b,b])
    return dict(**result,cubic_observed=masks['cubic'],quartic_observed=masks['quartic'],
        hessian=hscans[0]['reference_hessian'],elapsed_s=time.perf_counter()-tic,
        derivative_packets={key:provider.packet_calls[key]-before.get(key,0) for key in ['energy','gradient','hessian']})


def run_acquisition():
    start=time.perf_counter();pes=FormaldehydeSurface()
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    path=json.loads((REPORT/'tiered_irc_validation.json').read_text())
    xyz=np.array(previous['saddle']['xyz_A']);freq,vectors=modes(pes,xyz,MASSES)
    minimum=align_eckart(np.array(previous['minimum']['xyz_A']),xyz,MASSES)
    rf,rv=modes(pes,minimum,MASSES);J=rv.T@vectors;definition=saddle_definition(xyz)
    references=np.load(REPORT/'tiered_irc_fields.npz');archive={}
    record=dict(schema='matrix.pas_h2co.qualification.v1',machine='local laptop',
        hierarchy_doi='10.1021/acs.jctc.5c02123',status='running screening and acquisitions',
        screening_thresholds=dict(alpha=.05,beta=.5,endpoint_reaction_weight=.05,endpoint_mode_weight=.5),
        observable_refinement_tolerance='5% finite canonical flux at 600/800/1000 K; no 1 cm^-1 cutoff',
        endpoint_overlap_cartesian=J,reactant_frequencies_cm=rf,temperatures_K=[500.,600.,800.,1000.,1500.],
        electronic_barrier_cm=previous['forward_classical_barrier_kcal']*CM_KCAL,
        rotational_symmetry=dict(reactant=2,TS=1,additional_path_degeneracy=1),
        reference_scope='complete cubic and Hessian-scan quartics; four-distinct quartics omitted',charts={})
    for kind in ['internal','cartesian']:
        provider=FieldProvider(pes,xyz,freq,vectors,kind,definition)
        C=references[f'{kind}_0_reference_C'];Q=references[f'{kind}_0_reference_Q']
        endpoint=J.copy()
        if kind=='internal':
            minimum_provider=FieldProvider(pes,minimum,rf,rv,kind,definition)
            Kts=provider.K*np.sqrt(abs(freq)/KANG)[None,:]
            Kr=minimum_provider.K*np.sqrt(rf/KANG)[None,:]
            # The common factor in the oscillator scaling cancels in this ratio.
            endpoint=np.linalg.solve(Kr,Kts)
        alternate_endpoint=endpoint.copy() if kind=='internal' else None
        endpoint=J.copy()
        endpoint_norm=np.linalg.norm(endpoint,axis=0)
        endpoint_normalized=endpoint/endpoint_norm[None,:]
        H=provider.hessian(np.zeros(6));metric=metric_jet(provider.geometry,MASSES,6)
        nf=normal_form(H,C,Q,metric,window=100.)
        screened=screen_pas_modes(nf.field.signed_frequencies_cm,nf.field.cubic_cm,vectors,
            primary_modes=[0],reaction_mode=0,metric_first_cm=nf.field.metric_first_cm,
            alpha_threshold=.05,beta_threshold=.5,endpoint_overlap=endpoint_normalized)
        alternate_screen=None
        if alternate_endpoint is not None:
            alternate_screen=screen_pas_modes(nf.field.signed_frequencies_cm,nf.field.cubic_cm,vectors,
                primary_modes=[0],reaction_mode=0,metric_first_cm=nf.field.metric_first_cm,
                alpha_threshold=.05,beta_threshold=.5,
                endpoint_overlap=alternate_endpoint/np.linalg.norm(alternate_endpoint,axis=0)[None,:])
        sample_states=states(2);cache={}
        def evaluate(index,c,q,tiers):
            key=(c.tobytes(),q.tobytes())
            if key not in cache:
                trial=normal_form(H,c,q,metric,window=100.)
                flux=canonical_sctst_flux(trial,sample_states,action_interval=(-2.,2.),temperatures_K=[600.,800.,1000.],spectral_backend='sparse_blocks')
                [transition_state_channel_matrix(trial,I,sample_states)[0,0].real for I in [-.2,0.,.2]]
                cache[key]=flux['log_flux']
            return cache[key]
        plan=classify_anharmonic_modes([(C,Q)],evaluate,reaction_mode=0,
            absolute_tolerance=np.full(3,np.log(1.05)),projection_model='pas_coverage')
        item=dict(screening=screened,endpoint_overlap=endpoint,endpoint_column_norms=endpoint_norm,
            endpoint_convention='aligned mass-weighted Cartesian endpoint modes, column-normalized screening weights',
            common_GIC_endpoint_screening=alternate_screen,common_GIC_endpoint_map=alternate_endpoint,
            observable_refinement=plan,irc_controls=[])
        record['charts'][kind]=item;save(record)
        archive[f'{kind}_metric_G'],archive[f'{kind}_metric_G1'],archive[f'{kind}_metric_G2']=metric[:3]
        archive[f'{kind}_metric_scalar']=np.array(metric[3]);archive[f'{kind}_H']=H
        for number,row in enumerate(path['charts'][kind]['points']):
            z=np.array(row['coordinates']);result=acquire(provider,z,plan['primary_modes'],plan['auxiliary_modes'])
            c,q=[np.nan_to_num(result[name]) for name in ['cubic','quartic']]
            cr=references[f'{kind}_{number}_reference_C'];qr=references[f'{kind}_{number}_reference_Q']
            model=pas_coverage_projection(cr,qr,reaction_mode=0,primary_modes=plan['primary_modes'],auxiliary_modes=plan['auxiliary_modes'])
            errors={name:float(np.max(abs(result[name][result[name+'_observed']]-ref[result[name+'_observed']])))
                    for name,ref in [('cubic',cr),('quartic',qr)]}
            heldout=row['arc_A_sqrt_amu']==.385
            item['irc_controls'].append(dict(branch=row['branch'],arc=row['arc_A_sqrt_amu'],
                independent_holdout=heldout,measured_derivative_max_errors_cm=errors,
                explicit_closure_error_cm=dict(cubic=float(np.max(abs(c-cr))),quartic=float(np.max(abs(q-qr)))),
                elapsed_s=result['elapsed_s'],derivative_packets=result['derivative_packets']))
            archive[f'{kind}_{number}_acquired_C']=c;archive[f'{kind}_{number}_acquired_Q']=q
            archive[f'{kind}_{number}_model_C']=model['cubic'];archive[f'{kind}_{number}_model_Q']=model['quartic']
            if number==0:
                archive[f'{kind}_TS_C']=c;archive[f'{kind}_TS_Q']=q
            print(kind,'acquired',number,'P',plan['primary_modes'],'A',plan['auxiliary_modes'],errors,flush=True)
            save(record)
        item['provider_total_packets']=dict(provider.packet_calls)
        np.savez_compressed(ARCHIVE,**archive)
    record['acquisition_elapsed_s']=time.perf_counter()-start;record['status']='screening and real acquisition complete; rate convergence pending'
    np.savez_compressed(ARCHIVE,**archive);save(record)
    return record

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['acquisition'],default='acquisition');args=parser.parse_args()
    run_acquisition()
