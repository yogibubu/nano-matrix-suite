"""Incremental verification against a complete independent replay."""
from itertools import combinations_with_replacement
from pathlib import Path
import json,sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import verify_sparse_cascade as verify
from cascade_degree_coverage import pt2_d3_selection, _paired_zeros
from replay_verified_cascade import propagate
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def test_incremental_results_equal_full_replay_and_reject_mutation(tmp_path,monkeypatch):
    model=tmp_path/'model';case=tmp_path/'case';out=tmp_path/'output'
    for p in (model,case,out,out/'bare_parts'):p.mkdir()
    states=np.array([np.bincount(m,minlength=2) for q in range(4) for m in combinations_with_replacement(range(2),q)])
    e=states@np.array([700.,1100.]);n=len(e)
    np.savez(model/'reference.npz',states=states,frequencies_cm=[700.,1100.],energies_cm=e,
             deperturbed_cm=e,block_count=0,identity='test',zero_point_cm=900.)
    initial=np.zeros(n);initial[np.argmax(e)]=1
    edges=np.arange(0,3401,50.)
    np.savez(model/'preparation.npz',initial_population=initial,frequency_edges_cm=edges)
    for name in ('field.npz','dipole.npz'):np.savez(case/name,value=0.)
    (out/'cache_provenance.json').write_text('{}')
    pairs=np.array(list(combinations_with_replacement(range(n),2)))
    rng=np.random.default_rng(731)
    orders=(rng.normal(size=(len(pairs),3,6))+1j*rng.normal(size=(len(pairs),3,6)))*.01
    degree=pt2_d3_selection(states)
    orders[_paired_zeros(pairs,degree.q3,degree.active)]=0
    # This test concerns journal reuse/projection; the synthetic moments are
    # arbitrary coherent complex orders satisfying the qualified degree zeros.
    np.savez(out/'bare_parts/part_00000000.npz',identity='test',pairs=pairs,orders=orders)
    cache={tuple(p):v for p,v in zip(pairs,orders)}
    rates={}
    for source in range(1,n):
        lower=np.flatnonzero(e<e[source]);m=[]
        for i in lower:
            value=cache[min(i,source),max(i,source)].sum(0)
            m.append(value.conjugate() if i<=source else value)
        value=np.asarray(m).reshape(-1,2,3)
        rate=EINSTEIN_PER_CM3_AU2*(e[source]-e[lower])[None,:]**3*np.sum(abs(value)**2,axis=2).T
        rates[source]=(lower,rate)
    held=1
    acquired={i:v for i,v in rates.items() if i!=held}
    def save_cascade():
        result=propagate(e,initial,acquired,edges)
        np.savez(out/'cascade.npz',**{k:result[k] for k in ('frontier','terminal','visits','photon_yields','emitted_energy_histogram_cm')})
    for i,(lower,rate) in acquired.items():
        np.savez(out/f'source_{i:06d}.npz',identity='test',source=i,lower=lower,rates=rate)
    monkeypatch.setattr(verify,'symmetry_sectors',lambda *a:(np.zeros(n,int),np.ones((1,1),bool),{}))
    command=['verify','--case',str(case),'--model',str(model),'--output',str(out)]
    monkeypatch.setattr(sys,'argv',command)
    save_cascade();verify.main()
    lower,rate=rates[held];acquired[held]=(lower,rate)
    np.savez(out/f'source_{held:06d}.npz',identity='test',source=held,lower=lower,rates=rate)
    save_cascade();verify.main()
    incremental=json.loads((out/'verification.json').read_text())
    with np.load(out/'spectrum.npz') as z:profile=z['CH_profile'].copy()
    assert incremental['incremental_replay'] and incremental['new_journal_parts']==0
    assert incremental['reused_verified_sources']>0
    # Repeated equal journal entries must not double a transition moment.
    np.savez(out/'bare_parts/part_00000001.npz',identity='test',pairs=pairs[:3],orders=orders[:3])
    verify.main()
    duplicate=json.loads((out/'verification.json').read_text())
    assert duplicate['summary']==incremental['summary']
    assert duplicate['canonical_bare_pairs']==incremental['canonical_bare_pairs']
    monkeypatch.setattr(sys,'argv',command+['--full-replay']);verify.main()
    full=json.loads((out/'verification.json').read_text())
    assert incremental['summary']==full['summary']
    assert incremental['unresolved_probability']==full['unresolved_probability']
    with np.load(out/'spectrum.npz') as z:np.testing.assert_array_equal(profile,z['CH_profile'])
    assert full['reused_verified_sources']==0
    monkeypatch.setattr(sys,'argv',command)
    field=case/'field.npz';payload=field.read_bytes();field.write_bytes(payload+b'mutation')
    with pytest.raises(ValueError,match='Changed verification field'):verify.main()
    field.write_bytes(payload)
    p=out/f'source_{held:06d}.npz';p.write_bytes(p.read_bytes()+b'mutation')
    with pytest.raises(ValueError,match='verified file changed'):verify.main()


def test_prefix_rejects_removal(tmp_path):
    p=tmp_path/'entry';p.write_text('fixed')
    recorded=verify._append_only([p],{})
    with pytest.raises(ValueError,match='removed'):verify._append_only([],recorded)
