"""Conditional microcanonical C--H profiles from translated resonant packets.

This is a statistical spectator calculation, not a resolved UV cascade. It
recomputes packet Hamiltonians and contact dipoles at every sampled occupation.
The lower endpoint is a deperturbed product state. Packet and sampling controls
must be reported; a cold polyad is not claimed to close all UV resonances.
"""
from pathlib import Path
from types import SimpleNamespace
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import argparse, hashlib, json, platform, sys, time
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from prepare_uv_statistical_field import setup
from continued_operators import energies,read_continuation,envelope,moment_orders
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.curvilinear_vpt2 import _resonance_kind


def importance_distribution(target,bias):
    target=np.asarray(target,float);bias=np.asarray(bias,float)
    if target.shape!=bias.shape or np.any(target<0) or not np.any(target>0) or np.any(bias<=0) or not np.all(np.isfinite(bias)):
        raise ValueError('finite positive proposal bias and nonnegative target required')
    target=target/target.sum();proposal=target*bias;proposal/=proposal.sum()
    ratio=np.divide(target,proposal,out=np.zeros_like(target),where=proposal>0)
    return proposal,ratio


def cold_packet_bias(s,linear,X,energy,result,cold_packet,return_components=False,continuation=None):
    with np.load(cold_packet) as z:strength=z['power_relative'][0]/z['gaps_cm']**4
    backgrounds=energies(s,linear,X,continuation)
    ans=np.zeros(len(s));offset=0;components=[]
    allstates=np.asarray(result.states);w=result.frequencies_cm
    bright=np.flatnonzero((allstates.sum(1)==1)&((allstates*w).sum(1)>2800))
    for block in result.blocks:
        ix=np.asarray(block['indices'])
        if not np.intersect1d(ix,bright).size:continue
        template=allstates[ix];_,U=np.linalg.eigh(block['hamiltonian_cm'])
        rootstrength=strength[offset:offset+len(ix)];offset+=len(ix)
        barestrength=abs(U)**2@rootstrength
        if continuation is None:delta=template@linear+np.einsum('bi,ij,bj->b',template,X,template,optimize=True)+2*(s@X)@template.T
        else:delta=np.array([energies(s+pattern,linear,X,continuation)-backgrounds for pattern in template]).T
        component=np.zeros(len(s))
        for k,pattern in enumerate(template):
            factor=np.ones(len(s))
            for mode in np.flatnonzero(pattern):
                for q in range(1,pattern[mode]+1):factor*=(s[:,mode]+q)/q
            shell=.1+np.exp(-.5*((backgrounds+delta[:,k]-energy)/200.)**2)
            component+=barestrength[k]*factor*abs(delta[:,k])**4*shell
        ans+=component;components.append(component)
    if offset!=len(strength) or not np.any(ans>0):raise ValueError('cold packet proposal disagrees with fixed supports')
    if return_components:return np.asarray(components).T
    return np.maximum(ans,ans.max()*1e-14)


def stratified_draw(target,proposal,strata,count,rng,allocation_scores=None):
    """Fixed allocation with exact finite-pool target/proposal weights."""
    strata=np.asarray(strata);_,labels=np.unique(strata,axis=0,return_inverse=True)
    masses=np.bincount(labels,weights=proposal);groups=np.flatnonzero(masses>0)
    if count<2*len(groups):raise ValueError('at least two samples per occupied stratum required')
    allocation=np.full(len(groups),2,int);remainder=count-allocation.sum()
    scores=masses if allocation_scores is None else np.asarray(allocation_scores,float)
    if scores.shape!=masses.shape or np.any(scores[groups]<=0):raise ValueError('positive allocation scores for every proposal stratum required')
    desired=remainder*scores[groups]/scores[groups].sum();extra=np.floor(desired).astype(int)
    allocation+=extra
    allocation[np.argsort(-(desired-extra),kind='stable')[:remainder-extra.sum()]]+=1
    indices=[];weights=[];sample_groups=[]
    for group,number in zip(groups,allocation):
        ix=np.flatnonzero(labels==group);chosen=rng.choice(ix,size=number,p=proposal[ix]/masses[group])
        indices.extend(chosen);weights.extend(count*masses[group]/number*target[chosen]/proposal[chosen]);sample_groups.extend([int(group)]*number)
    return np.asarray(indices),np.asarray(weights),np.asarray(sample_groups)


def sample_lower(w,linear,X,energy,count,seed,first=None,radiative_importance=False,result=None,cold_packet=None,stratify=False,continuation=None,pilot_directory=None,maximum_ch_class=2,hot_fermi_proposal=False):
    """Independent geometric importance proposals; resample uniform shell states.

    Proposal probabilities are known exactly. The bounded harmonic domain is
    explicit because a near-equilibrium quadratic energy is not globally stable.
    """
    rng=np.random.default_rng(seed); target=max(energy-3000.,100.)
    proposal_w=w if continuation is None else continuation[0]
    beta=brentq(lambda b: np.sum(proposal_w/np.expm1(b*proposal_w))-target,1e-6,.1)
    states=[];logs=[];total=0;boundary=0
    for _ in range(20):
        s=rng.geometric(-np.expm1(-beta*proposal_w),size=(25000,len(w)))-1
        harmonic=s@w; e=energies(s,linear,X,continuation)
        keep=(e>energy-3600)&(e<energy-2400)&(harmonic<1.5*energy+5000)
        boundary+=int(np.count_nonzero(keep&(harmonic>1.3*energy+5000)))
        states.append(s[keep]);logs.append(beta*(s[keep]@proposal_w));total+=len(s)
    s=np.concatenate(states);log=np.concatenate(logs)
    if not len(s):raise ValueError('empty importance shell')
    weights=np.exp(log-log.max());weights/=weights.sum()
    proposal=weights;importance=np.ones(len(weights))
    components=None
    if cold_packet is not None:
        components=cold_packet_bias(s,linear,X,energy,result,cold_packet,return_components=True,continuation=continuation)
        bias=np.maximum(components.sum(1),components.sum(1).max()*1e-14)
        proposal,importance=importance_distribution(weights,bias)
    elif radiative_importance:
        ch=np.flatnonzero(w>2800)
        lower=s@linear+np.einsum('bi,ij,bj->b',s,X,s,optimize=True)
        gap=linear[ch]+2*s@X[:,ch]+np.diag(X)[ch]
        harmonic_power=(w[ch]**4*np.sum(np.asarray(first)[:,ch]**2,axis=0)/2.)
        # The defensive floor preserves every target background. This guides
        # sampling; the exact importance weight restores the original model.
        shell=.1+np.exp(-.5*((lower[:,None]+gap-energy)/200.)**2)
        bias=np.sum((s[:,ch]+1)*harmonic_power*shell,axis=1)
        if not np.any(bias>0):raise ValueError('no harmonic C--H proposal intensity')
        bias=np.maximum(bias,np.max(bias)*1e-14)
        proposal,importance=importance_distribution(weights,bias)
    sample_groups=None;adaptive=None
    if stratify:
        if components is None:raise ValueError('polyad stratification requires --cold-packet-reference')
        strata=np.column_stack((np.minimum(s[:,w>2800].sum(1),maximum_ch_class),np.argmax(components,axis=1)))
        scores=None
        if pilot_directory is not None:
            from adaptive_uv_sampling import pilot_scores
            pilot_report=json.loads((pilot_directory/'report.json').read_text())
            record=next(r for r in pilot_report['records'] if r['energy_cm']==energy)
            with np.load(pilot_directory/f'E{energy:g}/profiles.npz') as z:pn=z['backgrounds'];hist=z['sample_histograms']
            oldweight=np.asarray(record['sampling']['sample_importance_weights'])
            intensity=np.max(hist.sum(2)/oldweight[:,None],axis=1)
            pc=cold_packet_bias(pn,linear,X,energy,result,cold_packet,return_components=True,continuation=continuation)
            pstrata=np.column_stack((np.minimum(pn[:,w>2800].sum(1),maximum_ch_class),np.argmax(pc,axis=1)))
            signatures,labels=np.unique(strata,axis=0,return_inverse=True);lookup={tuple(v):i for i,v in enumerate(signatures)}
            pg=np.array([lookup[tuple(v)] for v in pstrata])
            pilot_bias=np.maximum(pc.sum(1),components.sum(1).max()*1e-14)
            ratio=float(weights@bias)/pilot_bias
            proposal_control=None
            if hot_fermi_proposal:
                from hot_fermi_proposal import fermi_residues,hot_proxy
                terms=fermi_residues(result);hot=hot_proxy(s,linear,X,continuation,first,w,terms,energy)
                ph=hot_proxy(pn,linear,X,continuation,first,w,terms,energy)
                ph=np.maximum(ph,hot.max()*1e-14)
                cold_normalization=float(weights@bias);hot_normalization=float(weights@hot)
                cold_unit=bias/cold_normalization;hot_unit=hot/hot_normalization
                pcold=pilot_bias/cold_normalization;phot=ph/hot_normalization
                candidates=[]
                for mixing in np.linspace(0,1,11):
                    guide=.1+.9*((1-mixing)*pcold+mixing*phot)
                    candidates.append((float(np.mean(oldweight*intensity**2/guide)),float(mixing)))
                criterion,mixing=min(candidates)
                guide=.1+.9*((1-mixing)*cold_unit+mixing*hot_unit)
                proposal=weights*guide;proposal_normalization=float(proposal.sum());proposal/=proposal_normalization
                ratio=proposal_normalization/(.1+.9*((1-mixing)*pcold+mixing*phot))
                proposal_control=dict(acquired_Fermi_residues=len(terms),selected_pole_proxy_fraction=mixing,
                    defensive_target_mass=.1,pilot_second_moment_criterion=criterion,candidate_criteria=candidates,
                    scope='Proposal only; no force-field or transition-probability correction')
            mass=np.bincount(labels,weights=proposal)
            scores=pilot_scores(mass,pg,ratio,intensity,target_weights=oldweight if hot_fermi_proposal else None)
            previous=record['sampling'].get('adaptive_allocation') or {}
            draw_seed=max(seed,previous.get('independent_draw_seed',seed))+1000000
            rng=np.random.default_rng(draw_seed)
            adaptive=dict(pilot_directory=str(pilot_directory),independent_draw_seed=draw_seed,
                stratum_signatures=signatures.tolist(),proposal_stratum_mass=mass.tolist(),allocation_scores=scores.tolist(),
                hot_proposal_control=proposal_control,policy='80 percent pilot second-moment allocation plus 20 percent proposal mass; at least two independent evaluation samples per stratum')
        chosen,selected_weights,sample_groups=stratified_draw(weights,proposal,strata,count,rng,scores)
    else:
        chosen=rng.choice(len(s),size=count,replace=True,p=proposal);selected_weights=importance[chosen]
    return s[chosen],dict(proposals=total,accepted_shell=len(s),effective_sample_size=float(1/np.sum(weights**2)),
        beta_cm_inverse=beta,harmonic_domain_cm=1.5*energy+5000,outer_control_states=boundary,
        lower_energy_window_cm=[energy-3600,energy-2400],seed=seed,
        radiative_importance=radiative_importance,cold_packet_importance=str(cold_packet) if cold_packet is not None else None,
        sample_importance_weights=selected_weights.tolist(),sample_strata=sample_groups.tolist() if sample_groups is not None else None,
        adaptive_allocation=adaptive,maximum_CH_occupation_class=maximum_ch_class)


def packets(result,maximum_quanta):
    s=np.asarray(result.states);w=result.frequencies_cm
    bright=np.flatnonzero((s.sum(1)==1)&((s*w).sum(1)>2800))
    selected=[]
    for block in result.blocks:
        ix=np.asarray(block['indices'])
        if np.intersect1d(ix,bright).size:
            selected.append(s[ix[s[ix].sum(1)<=maximum_quanta]])
    return selected


def calculate(field,prop,result,linear,X,background,maximum_quanta,continuation=None,workspace=None):
    if workspace is not None:workspace.begin_packet()
    op=GVPT2EffectiveOperator(field) if workspace is None else workspace.operator
    templates=packets(result,maximum_quanta)
    total=1+sum(map(len,templates));states=[tuple(background)];blocks=[];offset=1
    eigen=[];gaps=[]
    lower=float(energies(background,linear,X,continuation))
    for template in templates:
        hot=template+background; states.extend(map(tuple,hot))
        H=np.diag(energies(hot,linear,X,continuation)-lower)
        for i,j in combinations(range(len(hot)),2):
            kind=_resonance_kind(tuple(template[i]),tuple(template[j]))
            if kind not in ('1-2','1-1','1-3','2-2'):continue
            window=op.fermi_window if kind=='1-2' else op.dd_window
            if abs((template[i]-template[j])@op.frequencies)>window:continue
            if kind!='1-2' and not _semidiagonal_quartic_edge_available(tuple(template[i]),tuple(template[j]),kind):continue
            value=float(np.real(op.coupling(tuple(hot[i]),tuple(hot[j]))))
            if continuation is not None:value*=float(envelope(hot[i],hot[j],*continuation))**(1 if kind=='1-2' else 2)
            H[i,j]=H[j,i]=value
        ev,U=np.linalg.eigh(H)
        if np.any(ev<=0):raise ArithmeticError('nonpositive conditional polyad transition energy')
        gaps.append(ev);eigen.append(U)
        blocks.append(dict(indices=np.arange(offset,offset+len(hot)),hamiltonian_cm=H))
        offset+=len(hot)
    hotresult=SimpleNamespace(frequencies_cm=result.frequencies_cm,states=tuple(states),blocks=tuple(blocks))
    # Both electrical and mechanical controls share one immutable field/mask.
    derivatives=SonicPropertyDerivatives(np.concatenate((prop.first,prop.first)),
        np.concatenate((prop.second,np.zeros_like(prop.second))),
        np.concatenate((prop.third,np.zeros_like(prop.third))))
    native=NativeResonantProperty.from_gvpt2(hotresult,field,derivatives,maximum_work=1000000000) if workspace is None else workspace.native_for(hotresult,background)
    raw=native.moments(np.repeat(np.asarray([background]),total-1,axis=0),np.asarray(states[1:]))
    if workspace is not None:workspace.last_raw_orders=raw.copy()
    if continuation is not None:raw=moment_orders(raw,np.repeat(np.asarray([background]),total-1,axis=0),np.asarray(states[1:]),*continuation)
    powers=[];offset=0
    for U,gap in zip(eigen,gaps):
        moment=np.einsum('ba,boc->aoc',U,raw[offset:offset+len(U)]).sum(1)
        powers.append(np.array([np.sum(abs(moment[:,:3])**2,1),np.sum(abs(moment[:,3:])**2,1)])*gap**4)
        offset+=len(U)
    return np.concatenate(gaps),np.concatenate(powers,axis=1),lower


_PROCESS_CONTEXT=None


def work_packet(arguments):
    global _PROCESS_CONTEXT
    inputs,diagonal,path,state,quanta,continuation_path=arguments
    if path.exists():
        with np.load(path) as z:
            if not np.array_equal(z['background'],state):raise ValueError('changed sample checkpoint')
        return str(path)
    with threadpool_limits(limits=1):
        from uv_packet_workspace import UVPacketWorkspace
        key=(str(inputs),str(diagonal),str(continuation_path))
        if _PROCESS_CONTEXT is None or _PROCESS_CONTEXT[0]!=key:
            field,prop,result=setup(inputs)
            with np.load(diagonal) as z:linear=z['linear_cm'];X=z['quadratic_cm']
            continuation=read_continuation(continuation_path,linear,X)
            joint=SonicPropertyDerivatives(np.concatenate((prop.first,prop.first)),np.concatenate((prop.second,np.zeros_like(prop.second))),np.concatenate((prop.third,np.zeros_like(prop.third))))
            workspace=UVPacketWorkspace(field,joint)
            _PROCESS_CONTEXT=(key,field,prop,result,linear,X,continuation,workspace)
        _,field,prop,result,linear,X,continuation,workspace=_PROCESS_CONTEXT
        gaps,power,lower=calculate(field,prop,result,linear,X,state,quanta,continuation,workspace)
        temporary=path.with_suffix('.pending.npz')
        np.savez_compressed(temporary,background=state,gaps_cm=gaps,power_relative=power,lower_cm=lower,bare_orders_au=workspace.last_raw_orders)
        temporary.replace(path)
    return str(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--diagonal',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--energies-cm',type=float,nargs='+',default=[42000.,53000.])
    p.add_argument('--samples',type=int,default=32);p.add_argument('--packet-quanta',type=int,default=3)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--radiative-importance',action='store_true')
    p.add_argument('--stratify',action='store_true')
    p.add_argument('--cold-packet-reference',type=Path)
    p.add_argument('--continuation',type=Path)
    p.add_argument('--pilot-profiles',type=Path);p.add_argument('--maximum-ch-class',type=int,default=2)
    p.add_argument('--hot-fermi-proposal',action='store_true')
    p.add_argument('--exact-lower-max-cm',type=float,default=0.,help='Enumerate all lower products when the shell ceiling is at most this value')
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    a.output.mkdir(parents=True,exist_ok=True);field,prop,result=setup(a.inputs)
    identity=dict(input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        (a.inputs/'field.npz',a.inputs/'dipole.npz',a.inputs/'reference.npz',a.diagonal)},
        packet_quanta=a.packet_quanta,radiative_importance=a.radiative_importance,stratify=a.stratify,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),operator_sha256=hashlib.sha256(Path(__file__).with_name('continued_operators.py').read_bytes()).hexdigest())
    identity['workspace_sha256']=hashlib.sha256(Path(__file__).with_name('uv_packet_workspace.py').read_bytes()).hexdigest()
    identity['adaptive_sampler_sha256']=hashlib.sha256(Path(__file__).with_name('adaptive_uv_sampling.py').read_bytes()).hexdigest()
    identity['maximum_ch_class']=a.maximum_ch_class
    identity['hot_fermi_proposal']=a.hot_fermi_proposal
    identity['exact_lower_max_cm']=a.exact_lower_max_cm
    identity['exact_enumerator_sha256']=hashlib.sha256(Path(__file__).with_name('enumerate_low_backgrounds.py').read_bytes()).hexdigest() if a.exact_lower_max_cm else None
    identity['hot_proposal_sha256']=hashlib.sha256(Path(__file__).with_name('hot_fermi_proposal.py').read_bytes()).hexdigest() if a.hot_fermi_proposal else None
    if a.continuation is not None:
        identity['continuation_sha256']=hashlib.sha256(a.continuation.read_bytes()).hexdigest()
        identity['energy_model_sha256']=hashlib.sha256(Path(__file__).with_name('boundary_anchored_statistical_tail.py').read_bytes()).hexdigest()
        identity['local_model_sha256']=hashlib.sha256(Path(__file__).with_name('local_occupation_continuation.py').read_bytes()).hexdigest()
    if a.cold_packet_reference is not None:
        identity['cold_packet_sha256']=hashlib.sha256(a.cold_packet_reference.read_bytes()).hexdigest()
        if a.packet_quanta!=3:raise ValueError('cold packet proposal requires the full three-quanta template reference')
    if a.pilot_profiles is not None:
        if not a.stratify:raise ValueError('independent-pilot allocation requires stratification')
        old=json.loads((a.pilot_profiles/'request.json').read_text())
        if old['input_sha256']!=identity['input_sha256'] or old.get('continuation_sha256')!=identity.get('continuation_sha256'):
            raise ValueError('pilot molecular field or continuation differs')
        paths=[a.pilot_profiles/'request.json',a.pilot_profiles/'report.json',*(a.pilot_profiles/f'E{E:g}/profiles.npz' for E in a.energies_cm if E)]
        identity['pilot_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if a.hot_fermi_proposal and a.pilot_profiles is None:raise ValueError('hot-pole proposal requires an independent pilot')
    request=a.output/'request.json'
    if request.exists() and json.loads(request.read_text())!=identity:raise ValueError('packet cache model or sampling protocol changed')
    if not request.exists() and list(a.output.glob('E*/packet_*.npz')):raise ValueError('old packet cache lacks a qualified model identity')
    request.write_text(json.dumps(identity,indent=2)+'\n')
    with np.load(a.diagonal) as z:linear=z['linear_cm'];X=z['quadratic_cm']
    continuation=read_continuation(a.continuation,linear,X)
    start=time.perf_counter();reports=[];grid=np.arange(2350.,3350.5,.5);edges=np.r_[grid-.25,grid[-1]+.25]
    # Triangularly apodized interferogram: sinc-squared ILS, FWHM 10 cm-1.
    x=np.arange(-400.,400.5,.5);kernel=np.sinc(x/(10/.8858929414))**2;kernel/=kernel.sum()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for energy in a.energies_cm:
            if energy==0:backgrounds=np.zeros((1,len(linear)),int);sampling=dict(scope='cold origin')
            elif 0<energy-2400<=a.exact_lower_max_cm:
                from enumerate_low_backgrounds import enumerate_lower_shell
                backgrounds,sampling=enumerate_lower_shell(result.frequencies_cm,linear,X,energy,continuation)
            else:backgrounds,sampling=sample_lower(result.frequencies_cm,linear,X,energy,a.samples,20261026+int(energy),prop.first,a.radiative_importance,result,a.cold_packet_reference,a.stratify,continuation,a.pilot_profiles,a.maximum_ch_class,a.hot_fermi_proposal)
            folder=a.output/f'E{energy:g}';folder.mkdir(exist_ok=True);profiles=[];counts=[]
            jobs=[(a.inputs,a.diagonal,folder/f'packet_{i:04d}.npz',state,a.packet_quanta,a.continuation) for i,state in enumerate(backgrounds)]
            for path in pool.map(work_packet,jobs,chunksize=1):
                print('saved',path,time.perf_counter()-start,flush=True)
            for i,state in enumerate(backgrounds):
                path=folder/f'packet_{i:04d}.npz'
                if path.exists():
                    with np.load(path) as z:
                        if not np.array_equal(z['background'],state):raise ValueError('changed sample checkpoint')
                        gaps=z['gaps_cm'];power=z['power_relative'];lower=float(z['lower_cm'])
                else:
                    gaps,power,lower=calculate(field,prop,result,linear,X,state,a.packet_quanta,continuation)
                    np.savez_compressed(path,background=state,gaps_cm=gaps,power_relative=power,lower_cm=lower)
                # A 400 cm-1 upper shell, not a canonical population at a fitted T.
                select=np.ones(len(gaps),bool) if energy==0 else abs(lower+gaps-energy)<=200
                importance=sampling.get('sample_importance_weights',[1.]*len(backgrounds))[i]
                profiles.append(np.array([np.histogram(gaps,edges,weights=row*select)[0] for row in power])*importance);counts.append(int(select.sum()))
                (a.output/'progress.json').write_text(json.dumps(dict(energy_cm=energy,completed=i+1,samples=len(backgrounds),seconds=time.perf_counter()-start)))
                print('packet',energy,i+1,len(backgrounds),time.perf_counter()-start,flush=True)
            raw=np.asarray(profiles);density=np.array([np.convolve(row,kernel,mode='same') for row in raw.mean(0)])
            np.savez_compressed(folder/'profiles.npz',grid_cm=grid,profiles_relative=density,sample_histograms=raw,backgrounds=backgrounds,sample_strata=np.asarray(sampling.get('sample_strata') or [0]*len(backgrounds)))
            summary=[]
            for name,y in zip(('M+E','M'),density):
                if not y.sum():
                    if not sampling.get('exact_enumeration'):raise ValueError('empty sampled upper shell')
                    summary.append(dict(model=name,peak_cm=None,centroid_cm=None,zero_emission=True))
                else:summary.append(dict(model=name,peak_cm=float(grid[np.argmax(y)]),centroid_cm=float(grid@y/y.sum())))
            reports.append(dict(energy_cm=energy,samples=len(backgrounds),sampling=sampling,profiles=summary,
                selected_upper_roots=sum(counts),packet_quanta=a.packet_quanta,packet_sizes=list(map(len,packets(result,a.packet_quanta)))))
            (a.output/'report.json').write_text(json.dumps(dict(host=platform.node(),seconds=time.perf_counter()-start,records=reports,
                continuation=str(a.continuation) if a.continuation else None,scope='Conditional statistical spectator profiles. Lower endpoints deperturbed; translated cold packets are not a globally closed UV variational space. No frequency shift fitted.',
                instrument='10 cm-1 FWHM sinc-squared; truncation +/-400 cm-1',new_electronic_jobs=0),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
