"""Prospective whole-polyad validation of an existing algebraic rate surrogate.

Uses archived complete cascade columns; no force-field or property acquisition.
Prepare, fit and evaluate are separate processes. Fit opens calibration only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel,fit_gvpt2_rate_model,_channel
from matrix_trinity.gvpt2_rate_selection import subset_reference
from matrix_trinity.gvpt2_conditional_rates import ConditionalQuantumRateModel,fit_conditional_quantum_rates


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,value):
    temp=p.with_suffix('.pending.json');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(p)


def prepare(a):
    out=a.directory;out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise ValueError('Frozen split exists; do not overwrite it')
    with np.load(a.cascade/'model/reference.npz') as z:
        states=z['states'];energies=z['energies_cm'];identity=str(z['identity']);group=np.arange(len(states))
        for k in range(int(z['block_count'])):
            ix=z[f'indices_{k}'];group[ix]=int(min(ix))
    with np.load(a.case/'field.npz') as z:c=z['cubic_cm']
    scores=np.linalg.norm(c,axis=2);mode_pairs=sorted(((i,j) for i in range(states.shape[1]) for j in range(i+1,states.shape[1])),key=lambda pair:(-scores[pair],pair))[:64]
    with np.load(a.case.parent/'reference.npz') as z:char=np.sign(np.diagonal(z['symmetry_actions'],axis1=1,axis2=2)).astype(int)
    with np.load(a.case/'dipole.npz') as z:dc=np.array([char[:,np.argmax(abs(d))] for d in z['D1']])
    characters=np.prod(np.where(states[:,:,None]%2,char.T[None],1),axis=1)
    pairs=[];rates=[];allowed=[];full_totals=np.zeros((2,len(states)));source_files=[]
    lookup={tuple(s):i for i,s in enumerate(states)}
    for f in sorted((a.cascade/'acquisition').glob('source_*.npz')):
        with np.load(f) as z:
            if str(z['identity'])!=identity:raise ValueError('Different fixed cascade identity')
            source=int(z['source']);lower=z['lower'];r=z['rates'];full_totals[:,source]=r.sum(axis=1)
            positions={int(v):k for k,v in enumerate(lower)}
            for mode in np.flatnonzero(states[source]):
                target=states[source].copy();target[mode]-=1;ell=lookup.get(tuple(target))
                if ell is None or ell not in positions:continue
                ok=any(np.array_equal(characters[source]*characters[ell],d) for d in dc)
                value=r[:,positions[ell]]
                if not ok and np.any(value!=0):raise ValueError('Forbidden nonzero source rate')
                pairs.append((source,ell));rates.append(value);allowed.append(ok)
        source_files.append(f)
    pairs=np.asarray(pairs,int);rates=np.asarray(rates).T;allowed=np.asarray(allowed,bool)
    # Split is a function only of occupation/state-block identity and a fixed seed.
    held=np.array([int(hashlib.sha256(f'20261026:polyad:{int(g)}'.encode()).hexdigest()[:8],16)%4==0 for g in group])
    anchors={int(group[np.argmin(states.sum(axis=1))])}
    # Keep a topology-only hot witness per allowed mode family in calibration.
    delta=states[pairs[:,0]]-states[pairs[:,1]];families=np.argmax(delta,axis=1)
    for mode in sorted(set(families[allowed])):
        rows=np.flatnonzero(allowed&(families==mode))
        witness=min(rows,key=lambda k:(states[pairs[k,1]].sum()==0,int(pairs[k,0]),int(pairs[k,1])))
        anchors.update(map(int,group[pairs[witness]]))
    held[np.isin(group,list(anchors))]=False
    for g in np.unique(group):
        if len(set(held[group==g]))!=1:raise ValueError('Polyad leakage')
    np.savez_compressed(out/'split.npz',held_out_states=held,polyad_group=group,pairs=pairs,allowed=allowed,
        rate_family_modes=families,full_column_rate_sums=full_totals)
    controls=dict(mode_pairs=mode_pairs,rate_degree=1,latent_penalty=100.,coefficient_penalty=.1,
        anchor_ground_energy=True,latent_parameter_bound=1.,energy_tolerance_cm=5.,
        rate_floor_s_inverse=1e-3,maximum_parameters=12000,maximum_workspace_bytes=4*1024**3,max_nfev=300)
    for model_index,name in enumerate(('ME','M')):
        reference=GVPT2RateReference(states,energies,pairs,rates[model_index],allowed,identity,
            provenance=dict(cascade_identity=identity,rate_scope='Complete one-quantum-lowering family list for acquired columns; not all physical decay channels.'))
        reference.save(out/f'reference_{name}.json')
        subset_reference(reference,~held).save(out/f'calibration_{name}.json')
    protocol=dict(seed=20261026,states=len(states),modes=states.shape[1],complete_source_columns=len(source_files),
        selected_pairs=len(pairs),allowed_pairs=int(allowed.sum()),held_out_energy_states=int(held.sum()),
        held_out_source_columns=int(len(set(pairs[held[pairs[:,0]],0]))),
        held_out_cold_pairs=int(sum(held[pairs[:,0]]&(states[pairs[:,1]].sum(axis=1)==0))),
        held_out_hot_pairs=int(sum(held[pairs[:,0]]&(states[pairs[:,1]].sum(axis=1)>0))),
        group_rule='Whole original full-reference resonance blocks held together; isolated states form singleton groups.',
        split_rule='SHA256 fixed seed and minimum block state index modulo 4; ground block and topology-only hot family witnesses anchored in calibration.',
        feature_rule='64 mode pairs ranked by norm of supplied cubic slice over third index; fixed physical input, no held-out outcome used.',
        branching_scope='Conditional branching over one-quantum-lowering channels, matching formaldehyde model family scope; excluded full-column rate mass reported separately.',
        controls=controls,conditional_controls=dict(maximum_iterations=100,maximum_family_pairs=2000,maximum_workspace_bytes=256*1024**2),
        no_new_electronic_jobs=True,no_new_reference_moments=True,
        source_sha256={str(f):digest(f) for f in [a.cascade/'model/reference.npz',a.case/'field.npz',a.case/'dipole.npz',Path(__file__),*source_files]},
        frozen_artifacts={str(f.name):digest(f) for f in [out/'split.npz',*[out/f'{kind}_{name}.json' for kind in ('reference','calibration') for name in ('ME','M')]]})
    write(out/'protocol.json',protocol);print(json.dumps({k:v for k,v in protocol.items() if k not in ('source_sha256','frozen_artifacts','controls')},indent=2),flush=True)


def fit(a):
    p=a.directory;protocol=json.loads((p/'protocol.json').read_text());start=perf_counter()
    f=p/f'calibration_{a.model}.json'
    if digest(f)!=protocol['frozen_artifacts'][f.name]:raise ValueError('Changed calibration')
    ref=GVPT2RateReference.load(f)
    write(p/f'status_{a.model}.json',dict(phase='joint-fit',host='MAC-STUDIO'))
    print('Joint fit',a.model,len(ref.occupations),'states',len(ref.pairs),'pairs',flush=True)
    existing=p/f'joint_{a.model}.json'
    amendment=p/'implementation_amendment.json'
    preserved=json.loads(amendment.read_text()).get('preserved_joint_models',{}) if amendment.exists() else {}
    if existing.name in preserved:
        if digest(existing)!=preserved[existing.name]:raise ValueError('Changed preserved calibration fit')
        model=EffectiveQuantumRateModel.load(existing)
    else:
        model=fit_gvpt2_rate_model(ref,**protocol['controls']);model.save(existing)
    write(p/f'status_{a.model}.json',dict(phase='conditional-fit',joint_seconds=perf_counter()-start))
    keys=[_channel(ref.occupations[i],ref.occupations[j],ref.sectors[i],ref.sectors[j]) for i,j in ref.pairs]
    from collections import Counter
    counts=Counter(key for key,ok in zip(keys,ref.allowed) if ok)
    # A likelihood kernel needs at least three pairs. Sparse calibration-only
    # families remain represented by the preserved joint model; no zero is
    # substituted for an untrained conditional head.
    keep=np.array([counts[key]>=3 for key in keys])
    selected=GVPT2RateReference(ref.occupations,ref.energies_cm,ref.pairs[keep],ref.rates_s_inverse[keep],ref.allowed[keep],
        ref.coordinate_id,ref.sectors,ref.branches,ref.provenance)
    conditional=fit_conditional_quantum_rates(selected,base_model=model,**protocol['conditional_controls'])
    conditional.save(p/f'conditional_{a.model}.json')
    write(p/f'status_{a.model}.json',dict(phase='fitted',seconds=perf_counter()-start,
        frozen_joint_sha256=digest(p/f'joint_{a.model}.json'),frozen_conditional_sha256=digest(p/f'conditional_{a.model}.json'),
        external_reference_opened=False,fit_diagnostics=model.diagnostics))


def evaluate(a):
    p=a.directory;protocol=json.loads((p/'protocol.json').read_text());split=np.load(p/'split.npz');held=split['held_out_states']
    results=[]
    for k,name in enumerate(('ME','M')):
        status=json.loads((p/f'status_{name}.json').read_text())
        if status['phase']!='fitted':raise ValueError('Fit must be frozen before evaluation')
        reference=GVPT2RateReference.load(p/f'reference_{name}.json');n=reference.occupations;pairs=reference.pairs;high,low=pairs.T
        for kind,cls in [('joint',EffectiveQuantumRateModel),('conditional',ConditionalQuantumRateModel)]:
            f=p/f'{kind}_{name}.json'
            if digest(f)!=status[f'frozen_{kind}_sha256']:raise ValueError('Changed frozen fit')
            model=cls.load(f);e=model.energies(n,allow_extrapolation=True)
            supported=np.ones(len(pairs),bool)
            if kind=='conditional':
                supported=np.array([not ok or _channel(n[i],n[j],'scalar','scalar') in model.heads for (i,j),ok in zip(pairs,reference.allowed)])
                if np.any(held[high]&~supported):raise ValueError('Conditional test contains untrained families; do not score them as zeros')
            pred=model.rates(n[high],n[low],allowed=reference.allowed&supported,allow_extrapolation=True)
            rows=held[high];truth=reference.rates_s_inverse;refsum=np.bincount(high,weights=truth,minlength=len(n));predsum=np.bincount(high,weights=pred,minlength=len(n))
            b0=np.divide(truth,refsum[high],out=np.zeros(len(truth)),where=refsum[high]>0);b1=np.divide(pred,predsum[high],out=np.zeros(len(pred)),where=predsum[high]>0)
            tv=.5*np.bincount(high,weights=abs(b1-b0),minlength=len(n));tv[(refsum>0)&(predsum==0)]=1.
            energy_error=e[held]-reference.energies_cm[held];bright=held&(refsum>0)
            qualified=kind=='joint' or bool(model.diagnostics['likelihood_converged'])
            row=dict(model=name,estimator=kind,qualified_for_primary_comparison=qualified,untrained_test_pairs=int(sum(held[high]&~supported)),conditional_training_only_unsupported_pairs=int(sum(~supported)),held_out_energy_rmse_cm=float(np.sqrt(np.mean(energy_error**2))),
                held_out_rate_relative_L1=float(abs(pred[rows]-truth[rows]).sum()/truth[rows].sum()),
                mean_conditional_branching_TV=float(tv[bright].mean()),held_out_bright_columns=int(bright.sum()),
                held_out_rate_sum_s_inverse=float(truth[rows].sum()),
                selected_fraction_of_full_heldout_rate=float(truth[rows].sum()/split['full_column_rate_sums'][k,held].sum()),
                negative_or_zero_predicted_gaps=int(sum(rows&reference.allowed&(e[high]<=e[low]))))
            for label,mask in [('cold',n[low].sum(axis=1)==0),('hot',n[low].sum(axis=1)>0)]:
                pick=rows&mask;den=float(truth[pick].sum());row[label]=dict(pairs=int(pick.sum()),rate_relative_L1=None if den==0 else float(abs(pred[pick]-truth[pick]).sum()/den))
            saved_pred=pred.copy();saved_pred[~supported]=np.nan
            np.savez_compressed(p/f'predictions_{kind}_{name}.npz',energies_cm=e,rates_s_inverse=saved_pred,supported_pairs=supported,held_out_states=held,pairs=pairs,reference_rates_s_inverse=truth)
            results.append(row)
    write(p/'report.json',dict(verified=True,primary_estimator='joint',conditional_scope='Exploratory kernel comparison; likelihood convergence flags govern qualification, not metric replay.',results=results,protocol_sha256=digest(p/'protocol.json'),
        scope=protocol['branching_scope'],new_reference_moments=0,new_electronic_jobs=0));print(json.dumps(results,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','fit','evaluate'))
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--case',type=Path);p.add_argument('--cascade',type=Path)
    p.add_argument('--model',choices=('ME','M'),default='ME');a=p.parse_args()
    with threadpool_limits(limits=4):globals()[a.phase](a)


if __name__=='__main__':main()
