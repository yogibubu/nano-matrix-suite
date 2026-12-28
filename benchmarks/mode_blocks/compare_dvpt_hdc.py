"""Matched cold-polyad control of bare DVPT2 moments and HDCPT2 frequencies.

Uses saved coherent deperturbed moment orders. Variational coefficients are
applied only to the comparison curve, never to the proposed DVPT2/HDCPT2 curve.
This finite-domain ablation is not an experimental validation.
"""
import argparse,hashlib,json,socket,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,sha,result_from_reference
from verify_cascade_probabilities import reference_columns
from native_hdc_state_energy import native_hdc_state_energies
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
from matrix_trinity.reduced_resonant_transitions import _gf2_reduce


def profile(frequencies,rates,grid):
    sigma=10./np.sqrt(8*np.log(2));out=np.zeros((len(grid),2))
    for start in range(0,len(frequencies),256):
        kernel=np.exp(-.5*((grid[:,None]-frequencies[None,start:start+256])/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        out+=kernel@rates[start:start+256]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','moment-model','archive','controls-json','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    a.output.mkdir(parents=True,exist_ok=True);started=time.time()
    fixed={str(q.resolve()):sha(q) for q in (a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',
        a.moment_model/'reference.npz',a.controls_json,Path(__file__),Path(__file__).with_name('native_hdc_state_energy.py'))}
    atomic(a.output/'inputs.json',fixed)
    def status(phase,**kw):
        r=dict(phase=phase,elapsed_s=time.time()-started,**kw);atomic(a.output/'status.json',r);print(json.dumps(r),flush=True)
    ref=np.load(a.model/'reference.npz');moment_ref=np.load(a.moment_model/'reference.npz');states=ref['states'];n=len(states)
    np.testing.assert_array_equal(moment_ref['states'][:n],states)
    for key in ('frequencies_cm','virtual_fermi_shifts','virtual_fermi_zero_cm'):
        np.testing.assert_array_equal(ref[key],moment_ref[key])
    vacuum=int(np.flatnonzero(states.sum(1)==0)[0]);w=ref['frequencies_cm']
    carrier=np.flatnonzero((w>=2800)&(w<=3400));lookup={tuple(s):i for i,s in enumerate(states)}
    units=np.eye(len(w),dtype=int);carrier_ids={lookup[tuple(units[i])] for i in carrier}
    if not carrier_ids:raise ValueError('No C-H carriers in the declared preparation interval')
    root_ids=set(carrier_ids)
    for k in range(int(ref['block_count'])):
        ix=set(map(int,ref[f'indices_{k}']))
        if carrier_ids&ix:root_ids.update(ix)
    root_ids=np.array(sorted(root_ids),int);columns=reference_columns(ref)
    needed=np.unique(columns[:,root_ids].indices)
    controls=json.loads(a.controls_json.read_text());hot_pairs=np.asarray([row['pair'] for row in controls['largest']],np.int64)
    hot_pairs=hot_pairs[np.all(hot_pairs<n,axis=1)];hot_lookup={tuple(pair):i for i,pair in enumerate(hot_pairs)}
    cold=np.zeros((n,3,6),complex);known=np.zeros(n,bool);hot=np.zeros((len(hot_pairs),3,6),complex);hot_known=np.zeros(len(hot_pairs),bool)
    journal_hash=hashlib.sha256();status('reading-saved-deperturbed-moments',cold_basis_states=len(needed),hot_controls=len(hot_pairs))
    for path in sorted((a.archive/'bare_parts').glob('part_*.npz')):
        if not path.stem[5:].isdigit():continue
        journal_hash.update(path.name.encode());journal_hash.update(bytes.fromhex(sha(path)))
        with np.load(path) as z:
            if str(z['identity'])!=str(moment_ref['identity']):raise ValueError('Moment identity differs')
            pairs=z['pairs'];orders=z['orders']
        selected=(pairs[:,0]==vacuum)&(pairs[:,1]<n)
        cold[pairs[selected,1]]=orders[selected];known[pairs[selected,1]]=True
        for row in np.flatnonzero(np.any(np.all(pairs[:,None,:]==hot_pairs[None,:,:],axis=2),axis=1)) if len(hot_pairs) else ():
            key=tuple(map(int,pairs[row]));position=hot_lookup.get(key)
            if position is not None:hot[position]=orders[row];hot_known[position]=True
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    modal=_modalize_sonic_field(field)
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(moment_ref),field,prop,
        modalized=modal,moment_cache_bytes=0,support_wave_limit=.3,maximum_work=1000000000)
    parity=np.packbits(states&1,axis=1,bitorder='little')
    forbidden=np.array([_gf2_reduce(int.from_bytes(row.tobytes(),'little'),provider.h_symmetry_basis)
        not in provider.allowed_property_cosets for row in parity])
    known|=forbidden
    missing=needed[~known[needed]]
    if len(missing):
        status('acquiring-missing-cold-controls',missing=len(missing))
        for start in range(0,len(missing),16):
            ids=missing[start:start+16]
            cold[ids]=provider.moments(np.repeat(states[vacuum:vacuum+1],len(ids),axis=0),states[ids]);known[ids]=True
    if not np.all(hot_known):raise ValueError('Selected saved hot controls are absent')
    energy_ids=np.unique(np.r_[vacuum,needed,hot_pairs.ravel()]);status('evaluating-HDCPT2-occupation-energies',states=len(energy_ids))
    phase=time.time();absolute,hdc_report=native_hdc_state_energies(field,states[energy_ids],modalized=modal)
    energy_seconds=time.time()-phase;energies=dict(zip(map(int,energy_ids),absolute));origin=energies[vacuum]
    hdc=np.array([energies[int(i)]-origin for i in needed]);bare=cold[needed].sum(1)
    mixed=np.asarray(columns[needed,:][:,root_ids].conj().T@bare)
    def strength(mu):return np.column_stack([np.sum(abs(mu[:,sl])**2,axis=1) for sl in (slice(0,3),slice(3,6))])
    bare_strength=strength(bare);mixed_strength=strength(mixed)
    np.testing.assert_allclose(bare_strength.sum(0),mixed_strength.sum(0),atol=1e-10,rtol=1e-8)
    gvpt_frequency=ref['energies_cm'][root_ids];dvpt_frequency=ref['deperturbed_cm'][needed]
    if np.any(hdc<=0) or np.any(gvpt_frequency<=0) or np.any(dvpt_frequency<=0):raise ValueError('Nonpositive cold transition')
    rates=[EINSTEIN_PER_CM3_AU2*f[:,None]**3*s for f,s in ((gvpt_frequency,mixed_strength),(dvpt_frequency,bare_strength),(hdc,bare_strength))]
    grid=np.linspace(2800.,3400.,2401);profiles=np.stack([profile(f,r,grid) for f,r in zip((gvpt_frequency,dvpt_frequency,hdc),rates)])
    l1=[(np.trapezoid(abs(profiles[i]-profiles[0]),grid,axis=0)/np.trapezoid(profiles[0],grid,axis=0)).tolist() for i in (1,2)]
    hot_frequency=np.array([abs(energies[int(j)]-energies[int(i)]) for i,j in hot_pairs]);hot_strength=strength(hot.sum(1))
    hot_rates=EINSTEIN_PER_CM3_AU2*hot_frequency[:,None]**3*hot_strength
    if not np.all(np.isfinite(hot_rates)):raise ValueError('Nonfinite hot-band rate')
    np.savez_compressed(a.output/'comparison.npz',cold_basis_indices=needed,mixed_root_indices=root_ids,
        frequency_GVPT2_cm=gvpt_frequency,frequency_DVPT2_cm=dvpt_frequency,frequency_HDCPT2_cm=hdc,
        deperturbed_moment_orders=cold[needed],rate_mixed=rates[0],rate_DVPT2=rates[1],rate_DVPT2_HDCPT2=rates[2],
        grid_cm=grid,profiles=profiles,hot_pairs=hot_pairs,hot_frequency_HDCPT2_cm=hot_frequency,hot_rate_DVPT2_HDCPT2=hot_rates)
    report=dict(verified=True,cold_basis_states=len(needed),cold_mixed_roots=len(root_ids),hot_controls=len(hot_pairs),
        proposed_intensities='Bare coherent deperturbed moments; no variational intensity correction',
        proposed_frequencies='Direct scalar HDCPT2 occupation-energy differences',HDCPT2=hdc_report,
        deperturbed_moment_journal_sha256=journal_hash.hexdigest(),same_deperturbed_moments_in_both_cold_curves=True,
        cold_strength_sum_bare=bare_strength.sum(0).tolist(),cold_strength_sum_mixed=mixed_strength.sum(0).tolist(),
        relative_CH_rate_profile_L1_DVPT2=l1[0],relative_CH_rate_profile_L1_DVPT2_HDCPT2=l1[1],
        cold_total_rate_s_inverse=[r.sum(0).tolist() for r in rates],HDCPT2_energy_seconds=energy_seconds,
        elapsed_s=time.time()-started,scope='Matched cold-polyad intensity ablation and selected bare hot rates in the saved finite root catalog; no complete-cascade or experimental validation')
    for path,digest in fixed.items():assert sha(Path(path))==digest
    atomic(a.output/'comparison.json',report);status('comparison-verified',elapsed_total_s=report['elapsed_s'])


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
