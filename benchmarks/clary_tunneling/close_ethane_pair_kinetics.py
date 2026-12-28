"""Close the frozen ethane pair check without acquiring any source energies."""
import argparse,json,pickle,hashlib
from pathlib import Path
import numpy as np
import refit_ethane_strong_pair as ref
ROOT=ref.ROOT
OUT=ROOT/'docs/reports/ethane_strong_pair_refit_20261102/kinetic_validation'

def operators(count):
    ref.guard();OUT.mkdir(exist_ok=True)
    cache=OUT/f'operators_M{count}.npz'
    import qualify_ethane_mixed_tail as original
    sources=[original.SOURCE,ref.DIAGONAL/'fit.json',ref.OUT/'fit.json',
             ROOT/'packages/matrix-dvr/src/matrix_dvr/rational_pair.py']
    identity=dict(assembly_schema='native-pair-galerkin.v1',count=count,
        bounds=[-9.,9.],primitive_basis=100,quadrature=212,
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sources})
    identity_path=OUT/f'operators_M{count}_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Frozen operator inputs changed; preserve checkpoints in a separate directory')
    ref.save(identity_path,identity)
    if cache.exists():return np.load(cache)
    from scipy.linalg import eigh
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    models=ref.fit();pair,potential,coupling=models[0]
    profiles=ref.diagonal_profiles();diagonal=[profiles[i]for i in sorted(profiles)]
    import qualify_ethane_mixed_tail as old
    p=np.load(old.SOURCE);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    rules=[];waves=[];derivatives=[];energies=[]
    for mode in pair:
        rule=sine_product_quadrature([[-9.,9.]],[100],[212]);q=rule['points'][:,0]
        B=rule['values'];D=-rule['momenta'][:,0].imag;V,G=diagonal[mode-1]
        e,U=eigh((D.T*(G(q)/2))@D+(B.T*V(q))@B,check_finite=False)
        rules.append(rule);waves.append(B@U[:,:count]);derivatives.append(D@U[:,:count]);energies.append(e[:count])
    q=np.stack(np.meshgrid(*[r['points'][:,0] for r in rules],indexing='ij'),axis=-1).reshape(-1,2)
    B=np.einsum('ia,jb->ijab',*waves).reshape(-1,count*count)
    D=[np.einsum('ia,jb->ijab',derivatives[0],waves[1]).reshape(-1,count*count),np.einsum('ia,jb->ijab',waves[0],derivatives[1]).reshape(-1,count*count)]
    G=np.zeros((len(q),2,2));i,j=pair;idx=np.array(pair)
    g1=p['G1'][np.ix_(idx,idx,idx)]*scale;g2=p['G2'][np.ix_(idx,idx,idx,idx)]*scale
    G[:]=p['G'][np.ix_(idx,idx)]*scale
    G+=np.einsum('abk,pk->pab',g1,q)+.5*np.einsum('abkl,pk,pl->pab',g2,q,q)
    sepG=np.zeros_like(G)
    for k,mode in enumerate(pair):
        V,M=diagonal[mode-1];sepG[:,k,k]=M(q[:,k])
        G[:,k,k]-=float(p['G'][mode,mode])*scale+g1[k,k,k]*q[:,k]+.5*g2[k,k,k,k]*q[:,k]**2
    r2=np.sum(q*q,axis=1);damping=np.exp(-np.maximum(r2/18.-1.,0.)**3)
    G=G*damping[:,None,None]+sepG
    minimum_metric=float(np.linalg.eigvalsh(G).min());minimum_potential=float(potential(q).min())
    if minimum_metric<=0 or minimum_potential<0:raise ValueError('Mixed fitted reference has an inadmissible remote metric/well')
    H0=np.diag((energies[0][:,None]+energies[1][None,:]).ravel())
    mixed=(B.T*coupling(q))@B
    for a in range(2):
        for b in range(2):mixed+=.5*(D[a].T*(G[:,a,b]-sepG[:,a,b]))@D[b]
    mixed=.5*(mixed+mixed.T)

    np.savez_compressed(cache,H0=H0,mixed=mixed,uncoupled_levels_cm=np.array([v-v[0]for v in energies]))
    return np.load(cache)


def track(count,initial_steps,diagnostic_levels=9):
    ref.guard()
    from scipy.linalg import eigh
    from matrix_rovib.subspace_transport import continue_spectral_coupling
    op=operators(count);H0=op['H0'];mixed=op['mixed']
    archived=np.load(ref.OUT/f'pair_1_4_M{count}.npz')['occupation_labeled_energies_cm']
    current=eigh(H0+mixed,eigvals_only=True,check_finite=False);current-=current[0]
    old=np.sort(archived.ravel());old-=old[0]
    error=float(np.max(abs(current-old)))
    if error>1e-7:raise ValueError('Reconstructed operator differs from the preserved variational spectrum')
    ref.save(OUT/f'operator_reproduction_M{count}.json',dict(maximum_eigenvalue_error_cm=error))
    if not 3 <= diagnostic_levels <= count:raise ValueError('diagnostic rectangle outside the modal basis')
    suffix='' if diagnostic_levels==9 else f'_D{diagnostic_levels}'
    destination=OUT/f'tracking_M{count}_S{initial_steps}{suffix}.npz'
    if destination.exists():return np.load(destination)
    checkpoint=destination.with_suffix('.checkpoint.npz')
    cohort=np.array([i*count+j for i in range(diagnostic_levels)for j in range(diagnostic_levels)])
    def persist(state):
        temporary=checkpoint.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,**state);temporary.replace(checkpoint)
        if state['accepted']%20==0:print('TRACK',count,initial_steps,state['position'],state['accepted'],state['rejected'],state['minimum'],flush=True)
    state=continue_spectral_coupling(H0.diagonal(),mixed,initial_steps=initial_steps,
        diagnostic_indices=cohort,resume=np.load(checkpoint) if checkpoint.exists() else None,checkpoint=persist)
    values=state['values'];minimum=state['minimum'];accepted=state['accepted'];rejected=state['rejected']
    table=values.reshape(count,count)-values[0]
    np.savez_compressed(destination,occupation_labeled_energies_cm=table,uncoupled_levels_cm=op['uncoupled_levels_cm'],minimum_selected_overlap=minimum,accepted_steps=accepted,rejected_steps=rejected)
    print('TRACK_DONE',count,initial_steps,accepted,rejected,minimum,flush=True)
    return np.load(destination)


def rates(count,steps,levels):
    ref.guard()
    from matrix_trinity.spectral_tail import anchor_mode_spectra
    from matrix_trinity.joint_spectral_tail import anchor_pair_spectrum
    import qualify_ethane_eight_point_tail as base
    base.OUT=ref.DIAGONAL
    raw=track(count,steps,max(9,levels))
    model=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0]['model']
    all_levels=np.load(ref.DIAGONAL/'independent_levels.npz')['levels_cm']
    anchored=anchor_mode_spectra(all_levels,model.fundamentals_cm[:6],np.diag(model.x_matrix_cm)[:6])['levels_cm']
    table=anchor_pair_spectrum(raw['occupation_labeled_energies_cm'][:levels,:levels],raw['uncoupled_levels_cm'][:,:levels],anchored[[0,3],:levels],model.x_matrix_cm[0,3])
    ref.save(OUT/f'anchored_M{count}_S{steps}_N{levels}.json',table)
    path=OUT/f'rates_M{count}_S{steps}_N{levels}.json'
    if not path.exists():base.rates(6,path,[0,3],table['levels_cm'])
    data=json.loads(path.read_text());baseline=json.loads((ref.DIAGONAL/'rates_6_modes.json').read_text())
    data.update(relative_change_from_same_six_mode_reference=np.asarray(data['spectral_rates'])/baseline['spectral_rates']-1,
        scope='matched fixed-gap six-mode spectral control; not the full-domain occupation production model',new_PES_calls=0,
        minimum_selected_overlap=float(raw['minimum_selected_overlap']))
    ref.save(path,data)
    print('RATE_DONE',count,steps,levels,100*np.asarray(data['relative_change_from_same_six_mode_reference']),flush=True)

def summarize():
    ref.guard()
    names=['rates_M24_S16_N9','rates_M20_S16_N9','rates_M24_S16_N8','rates_M24_S32_N9']
    data={n:json.loads((OUT/(n+'.json')).read_text())for n in names}
    chosen=data[names[0]];rate=np.asarray(chosen['spectral_rates'])
    tracking={}
    for count,steps in ((24,16),(24,32),(20,16)):
        raw=np.load(OUT/f'tracking_M{count}_S{steps}.npz')
        tracking[f'M{count}_S{steps}']={k:float(raw[k])for k in ['minimum_selected_overlap','accepted_steps','rejected_steps']}
    results=dict(temperatures_K=chosen['temperatures_K'],
        pair=[1,4],new_PES_calls=0,
        scope=chosen['scope'],tracking=tracking,
        relative_rate_changes_from_six_mode_control={n:np.asarray(d['relative_change_from_same_six_mode_reference'])for n,d in data.items()},
        maximum_basis_rate_change=float(np.max(abs(rate/np.asarray(data[names[1]]['spectral_rates'])-1))),
        maximum_table_rate_change=float(np.max(abs(rate/np.asarray(data[names[2]]['spectral_rates'])-1))),
        maximum_step_refinement_rate_change=float(np.max(abs(rate/np.asarray(data[names[3]]['spectral_rates'])-1))),
        maximum_conditional_pair_table_completion_fraction=float(np.max(chosen['joint_table_completion_fraction'])),
        coefficient_energy_threshold_cm=10.,
        caveat='selected pair sensitivity, not a complete molecular-spectrum error bound; table variation is retained explicitly',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [
            Path(__file__),ROOT/'packages/matrix-rovib/src/matrix_rovib/subspace_transport.py',
            ROOT/'packages/matrix-trinity/src/matrix_trinity/joint_spectral_tail.py',
            *[OUT/(n+'.json')for n in names],*sorted(OUT.glob('operators_M*_identity.json'))]})
    ref.save(OUT/'summary.json',results)
    print('SUMMARY',results['maximum_basis_rate_change'],results['maximum_table_rate_change'],results['maximum_step_refinement_rate_change'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['track','rates','summary']);p.add_argument('--count',type=int,default=24);p.add_argument('--steps',type=int,default=16);p.add_argument('--levels',type=int,default=9);a=p.parse_args()
    if a.stage=='track':track(a.count,a.steps,a.levels)
    elif a.stage=='rates':rates(a.count,a.steps,a.levels)
    else:summarize()
