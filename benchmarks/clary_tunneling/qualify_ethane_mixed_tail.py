"""Finite approved mixed-profile check using resident ESALC-I, fits and DVR."""
from pathlib import Path
import argparse,json,hashlib,socket,math
import numpy as np
import qualify_ethane_eight_point_tail as base
ROOT=base.ROOT; SOURCE=base.SOURCE
OUT=ROOT/'docs/reports/ethane_mixed_tail_20261102'
DIAGONAL=ROOT/'docs/reports/kinetic_tail_extension_20261102/ethane'
base.OUT=DIAGONAL
save=base.save

def select():
    base.host_guard()
    from matrix_gf.harmonic import CM_PER_HARTREE
    p=np.load(SOURCE);c=CM_PER_HARTREE*p['cubic'];d=CM_PER_HARTREE*p['quartic'];w=p['frequencies_cm']
    v=.5/np.tanh(1.438776877*w[1:7]/2000)
    def moment(n,var):return 0 if n%2 else math.prod(range(1,n,2))*var**(n/2)
    rows=[]
    for i in range(1,7):
        for j in range(i+1,7):
            terms=[(2,1,c[i,i,j]/2),(1,2,c[i,j,j]/2),(3,1,d[i,i,i,j]/6),(1,3,d[i,j,j,j]/6),(2,2,d[i,i,j,j]/4)]
            score=math.sqrt(sum(a*b*moment(m+r,v[i-1])*moment(n+s,v[j-1]) for m,n,a in terms for r,s,b in terms))
            rows.append(dict(modes=[i,j],mixed_RMS_cm=score,harmonic_cm=w[[i,j]],terms=terms))
    rows.sort(key=lambda r:-r['mixed_RMS_cm']);chosen=[];used=set()
    for r in rows:
        if used.isdisjoint(r['modes']):chosen.append(r);used.update(r['modes'])
        if len(chosen)==2:break
    if [r['modes'] for r in chosen]!=[[1,4],[2,3]]:raise ValueError('Approved selection differs')
    result=dict(selection='descending RMS mixed cubic/quartic potential under harmonic 1000 K populations; first two disjoint pairs among the six independently checked SAMs',temperature_K=1000,ranking=rows,chosen=chosen)
    save(OUT/'selection.json',result)
    return result

def acquire(extension=False):
    base.host_guard()
    from extend_polyatomic_campaign import chemical_chart,MASSES,ETHANE
    from matrix_smith.local_torsion import build_local_torsion_section
    from matrix_smith.frozen_gic_realization import frozen_gic_realization
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from qualify_public_pes import Surface,EH_KCAL,BOHR_ANG
    from matrix_dvr.analytic_surface import validate_sample_plan
    planpath=OUT/('extension_plan.json' if extension else 'acquisition_plan.json')
    budget=8 if extension else 16
    plan=json.loads(planpath.read_text())
    if plan['status']!='approved' or plan['new_scalar_PES_evaluation_budget']!=budget:raise ValueError('Explicit approved finite plan required')
    validate_sample_plan(sample_count=budget,sample_budget=budget)
    selection=select();p=np.load(SOURCE);xyz=p['xyz'];w=p['frequencies_cm']
    rows=json.loads((ETHANE/'path_chemical.json').read_text())['points'];center=next(r for r in rows if r['arc_A_sqrt_amu']==0)
    cov=np.asarray(center['tangent'])*np.repeat(np.sqrt(MASSES),3)
    section=build_local_torsion_section(chemical_chart(),xyz,MASSES,fixed_cartesian_covectors=cov[None])
    kscale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE*BOHR_ANG**2
    full=p['vectors']/np.repeat(np.sqrt(MASSES),3)[:,None]*np.sqrt(kscale/abs(w))[None,:]
    fingerprint=hashlib.sha256(SOURCE.read_bytes()+planpath.read_bytes()).hexdigest()
    path=OUT/('extension_samples.json' if extension else 'samples.json')
    ledger=json.loads(path.read_text()) if path.exists() else dict(source_fingerprint=fingerprint,original_PES_calls=0,samples=[],host=socket.getfqdn(),origin_cm=float(p['electronic_hartree'])*CM_PER_HARTREE)
    if ledger['source_fingerprint']!=fingerprint:raise ValueError('Preserved input identity changed')
    completed={(tuple(r['modes']),tuple(r['q'])) for r in ledger['samples']};pes=None
    for r in selection['chosen']:
        pair=r['modes'];geom=frozen_gic_realization(section.definition,xyz,MASSES,full[:,pair],OUT/('geometry_'+str(pair[0])+'_'+str(pair[1])))
        for radius in ((2.25,) if extension else (3.,1.5)):
            for sign in ((-1,-1),(-1,1),(1,-1),(1,1)):
                q=radius*np.array(sign);key=(tuple(pair),tuple(q))
                if key in completed:continue
                x,_,_=geom(q)
                if max(abs(section.torsion_displacement(x)))>1e-8:raise ValueError('Local torsion changed')
                if ledger['original_PES_calls']>=budget:raise RuntimeError('Approved budget exhausted; no automatic additions')
                if pes is None:pes=Surface('C2H6H-rev2019')
                ledger['original_PES_calls']+=1;save(path,ledger)
                e=float(pes(x))/EH_KCAL*CM_PER_HARTREE-ledger['origin_cm']
                if not np.isfinite(e):raise ValueError('Nonfinite acquired energy')
                ledger['samples'].append(dict(modes=pair,q=q,xyz=x,energy_cm=e,held_out=radius==1.5));save(path,ledger)
                print('ACQUIRED',pair,q.tolist(),e,'held_out',radius==1.5,flush=True)
    if len(ledger['samples'])!=budget:raise ValueError('Incomplete approved acquisition')

def profiles():
    base.host_guard()
    diagonal,diags=base.fitted_profiles();np.load(SOURCE)
    data=json.loads((OUT/'samples.json').read_text())
    if (OUT/'extension_samples.json').exists():data['samples']+=json.loads((OUT/'extension_samples.json').read_text())['samples']
    selection=select();result=[];diagnostics=[]
    for chosen in selection['chosen']:
        i,j=chosen['modes'];terms=chosen['terms']
        # Parity-resolved Taylor remainder: two radial anchors per parity.
        # It has no degree <=4 terms and vanishes on both coordinate axes.
        # The exterior damping is exactly one throughout the acquired disk.
        def mixed(q,terms=terms):
            q=np.asarray(q);a,b=q[:,0],q[:,1]
            return sum(v*a**m*b**n for m,n,v in terms)
        def design(q):
            a,b=np.asarray(q).T;r2=a*a+b*b
            leading=np.column_stack([a*a*b*b*r2,a*b*b*r2,a*a*b*r2,a*b*r2*r2])
            return np.concatenate([leading,leading*r2[:,None]],axis=1)
        def separable(q,i=i,j=j):return diagonal[i-1][0](q[:,0])+diagonal[j-1][0](q[:,1])
        records=[r for r in data['samples'] if r['modes']==[i,j]];train=[r for r in records if not r['held_out']]
        q=np.asarray([r['q'] for r in train]);y=np.asarray([r['energy_cm'] for r in train])-separable(q)-mixed(q)
        if len(train)!=8:raise ValueError('Two explicitly approved training radii required')
        coeff=np.linalg.solve(design(q),y)
        def coupling(q,mixed=mixed,coeff=coeff):
            q=np.asarray(q);r2=np.sum(q*q,axis=1)
            damping=np.exp(-np.maximum(r2/18.-1.,0.)**3)
            return (mixed(q)+design(q)@coeff)*damping
        def potential(q,sep=separable,c=coupling):return sep(q)+c(q)
        checks=[dict(q=r['q'],source_cm=r['energy_cm'],error_cm=float(potential(np.asarray([r['q']]))[0]-r['energy_cm'])) for r in records if r['held_out']]
        diagnostic=dict(modes=[i,j],mixed_polynomial_terms=terms,damping='unit inside acquired disk r^2<=18; exp(-(r^2/18-1)^3) outside',parity_remainder_coefficients=coeff,training_maximum_residual_cm=float(max(abs(design(q)@coeff-y))),held_out=checks,maximum_held_out_error_cm=max(abs(r['error_cm']) for r in checks),axis_profiles_preserved=True,local_jet_preserved_through=4)
        diagnostics.append(diagnostic);result.append((chosen['modes'],potential,coupling))
    save(OUT/'fit.json',dict(profiles=diagnostics,held_out_used_in_fit=False,maximum_held_out_error_cm=max(r['maximum_held_out_error_cm'] for r in diagnostics)))
    print('WITHHELD_ERRORS',[(r['modes'],r['maximum_held_out_error_cm']) for r in diagnostics],flush=True)
    return result


def spectra():
    base.host_guard()
    from scipy.linalg import eigh
    from scipy.optimize import linear_sum_assignment
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    models=profiles();fit=json.loads((OUT/'fit.json').read_text())
    diagonal,_=base.fitted_profiles();p=np.load(SOURCE);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    temperatures=np.array([200.,250.,300.,400.,500.,600.,800.,1000.]);beta=1.438776877/temperatures;results=[]
    for (pair,potential,coupling),audit in zip(models,fit['profiles']):
        if audit['maximum_held_out_error_cm']>10.:
            results.append(dict(modes=pair,qualified=False,reason='withheld energy gate failed',maximum_error_cm=audit['maximum_held_out_error_cm']))
            continue
        for count in (12,16,20,24):
            file=OUT/f'pair_{pair[0]}_{pair[1]}_M{count}.npz'
            if file.exists():continue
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
            # Adiabatic continuation defines occupation labels; no energy sorting
            # is used to assign the product-occupation coordinates.
            U=np.eye(count*count);previous=U;min_overlap=1.
            for step in range(1,17):
                e,u=eigh(H0+step/16*mixed,check_finite=False)
                _,assignment=linear_sum_assignment(-abs(previous.T@u)**2)
                u=u[:,assignment];e=e[assignment]
                thermal=H0.diagonal()-H0.diagonal().min()<6000
                min_overlap=min(min_overlap,float(np.min(np.sum(previous[:,thermal]*u[:,thermal],axis=0)**2)))
                previous=u
            ordered=np.sort(e);excitation=ordered-ordered[0]
            sep=(energies[0][:,None]+energies[1][None,:]).ravel();sep-=sep.min()
            Qc=np.exp(-beta[:,None]*excitation).sum(axis=1);Qs=np.exp(-beta[:,None]*sep).sum(axis=1)
            table=e.reshape(count,count);table-=table[0,0]
            np.savez_compressed(file,occupation_labeled_energies_cm=table,uncoupled_levels_cm=np.array([v-v[0] for v in energies]),coupled_partition=Qc,separable_partition=Qs,minimum_metric_cm=minimum_metric,minimum_potential_cm=minimum_potential,minimum_thermal_label_overlap=min_overlap,temperatures_K=temperatures)
            print('JOINT_SPECTRUM',pair,count,'partition ratio',Qc/Qs,'tracking',min_overlap,flush=True)
        files=[np.load(OUT/f'pair_{pair[0]}_{pair[1]}_M{n}.npz') for n in (12,16,20,24)]
        convergence=max(abs(files[-1]['coupled_partition']/files[-2]['coupled_partition']-1))
        results.append(dict(modes=pair,qualified=True,partition_20_to_24_relative_change=float(convergence),coupling_partition_change_percent=100*(files[-1]['coupled_partition']/files[-1]['separable_partition']-1),minimum_thermal_label_overlap=float(files[-1]['minimum_thermal_label_overlap'])))
    save(OUT/'spectra_summary.json',dict(temperatures_K=temperatures,pairs=results,scope='conditional coupled two-mode variational spectra; failed profile never passed to DVR'))


def rates():
    base.host_guard()
    import pickle
    from matrix_trinity.spectral_tail import anchor_mode_spectra
    from matrix_trinity.joint_spectral_tail import anchor_pair_spectrum
    model=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0]['model']
    raw_all=np.load(DIAGONAL/'independent_levels.npz')['levels_cm']
    anchored=anchor_mode_spectra(raw_all,model.fundamentals_cm[:6],np.diag(model.x_matrix_cm)[:6])['levels_cm']
    summary=json.loads((OUT/'spectra_summary.json').read_text());records=[]
    for result in summary['pairs']:
        if not result['qualified']:continue
        source=result['modes'];pair=[v-1 for v in source]
        reference=np.load(OUT/f'pair_{source[0]}_{source[1]}_M24.npz')
        for modal_count,levels in ((24,8),(24,9),(20,9)):
            reference=np.load(OUT/f'pair_{source[0]}_{source[1]}_M{modal_count}.npz')
            suffix='' if modal_count==24 else '_M20'
            table=anchor_pair_spectrum(reference['occupation_labeled_energies_cm'][:levels,:levels],
                reference['uncoupled_levels_cm'][:,:levels],anchored[pair,:levels],model.x_matrix_cm[tuple(pair)])
            save(OUT/f'anchored_pair_{source[0]}_{source[1]}_N{levels}{suffix}.json',table)
            output=OUT/f'rates_pair_{source[0]}_{source[1]}_N{levels}{suffix}.json'
            base.rates(replacement_count=6,output_name=output,joint_pair=pair,joint_pair_levels=table['levels_cm'])
            data=json.loads(output.read_text());old=json.loads((DIAGONAL/'rates_6_modes.json').read_text())
            data['relative_change_from_same_six_mode_reference']=np.asarray(data['spectral_rates'])/old['spectral_rates']-1
            data['diagonal_extension_PES_calls']=data.pop('original_PES_calls')
            data.update(original_PES_calls=24,reused_diagonal_PES_calls=24,
                reference='qualified conditional two-mode spectrum matched to full-field low levels; six-mode diagonal reference elsewhere',
                failed_mixed_profile_not_propagated=[1,4],
                mixed_control_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                    [Path(__file__),ROOT/'packages/matrix-trinity/src/matrix_trinity/joint_spectral_tail.py',
                     OUT/'fit.json',OUT/'samples.json',OUT/'extension_samples.json',
                     OUT/f'pair_{source[0]}_{source[1]}_M{modal_count}.npz']})
            save(output,data);records.append(dict(modes=source,levels_per_mode=levels,modal_basis_count=modal_count,relative_change_from_separable_reference=data['relative_change_from_same_six_mode_reference']))
    save(OUT/'rate_summary.json',dict(temperatures_K=old['temperatures_K'],pairs=records,unqualified_pair_not_propagated=[1,4],new_source_points=24,all_other_statistics_and_transmissions_unchanged=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['select','acquire','extend','fit','spectra','rates']);args=parser.parse_args()
    {'select':select,'acquire':acquire,'fit':profiles,'spectra':spectra,'rates':rates,'extend':lambda:acquire(True)}[args.stage]()
