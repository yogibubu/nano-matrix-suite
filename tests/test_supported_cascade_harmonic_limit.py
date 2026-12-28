"""The guarded resume conserves an exactly solvable harmonic cascade."""
from itertools import product
import json,socket,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Numerical cascade control runs only on Oracle')
@pytest.mark.parametrize('coefficient_budget',[0.,.001])
def test_harmonic_two_photon_cascade_after_support_extension(tmp_path,monkeypatch,coefficient_budget):
    import continue_supported_cascade as module
    import run_sparse_cascade as acquisition
    import verify_sparse_cascade as verification
    original_hooks=(acquisition.NativeResonantProperty,acquisition.symmetry_sectors,verification.symmetry_sectors)
    case=tmp_path/'case';old_model=tmp_path/'old';model=tmp_path/'new';archive=tmp_path/'archive';moments=tmp_path/'moments';out=tmp_path/'run'
    for p in (case,old_model,model,archive,moments/'bare_parts'):p.mkdir(parents=True)
    w=np.array([300.,1000.,3000.]);cubic=np.zeros((3,)*3);quartic=np.zeros((3,)*4)
    np.savez(case/'field.npz',frequencies_cm=w,cubic_cm=cubic,semidiagonal_quartic_cm=quartic,
        metric_first_cm=cubic,metric_second_cm=quartic,quartic_coverage='complete')
    first=np.eye(3)*.2
    np.savez(case/'dipole.npz',D1=first,D2=np.zeros((3,)*3),D3_repeated_model=np.zeros((3,)*4))
    old=np.array(sorted((s for s in product(range(3),repeat=3) if sum(s)<=2),key=lambda s:(sum(s),s)),np.int64)
    new=np.r_[old,[[3,0,0]]]
    for path,states,identity in ((old_model,old,'old'),(model,new,'new')):
        energy=states@w
        np.savez(path/'reference.npz',identity=identity,states=states,frequencies_cm=w,energies_cm=energy,
            deperturbed_cm=energy,zero_point_cm=w.sum()/2,block_count=0,explicit_resonance_pairs=np.empty((0,2),int),
            virtual_fermi_shifts=np.empty((0,3),int),virtual_fermi_zero_cm=1e-8)
        initial=np.zeros(len(states));initial[np.flatnonzero(np.all(states==[1,0,1],axis=1))[0]]=1
        np.savez(path/'preparation.npz',identity=identity,initial_population=initial,energies_cm=energy,
            frequency_edges_cm=np.arange(0.,6600.,100.))
    pairs=np.column_stack(np.triu_indices(len(old)));orders=np.zeros((len(pairs),3,6),complex)
    for k,(i,j) in enumerate(pairs):
        change=old[j]-old[i];active=np.flatnonzero(change)
        if len(active)==1 and abs(change[active[0]])==1:
            mode=int(active[0]);value=.2*np.sqrt(max(old[i,mode],old[j,mode])/2)
            orders[k,0,[mode,mode+3]]=value
    journal=moments/'bare_parts/part_000000000.npz'
    np.savez(journal,identity='new',pairs=pairs,orders=orders)
    original=journal.read_bytes()
    (moments/'refresh_validation.json').write_text(json.dumps(dict(verified=True,reference_identity='new')))
    # A slow checkpoint reconstruction must not consume the acquisition budget.
    original_clock=acquisition.perf_counter;offset=[0.]
    original_restore=acquisition.restore_pair_coverage
    def delayed_restore(*args,**kwargs):
        result=original_restore(*args,**kwargs);offset[0]+=10000.;return result
    monkeypatch.setattr(acquisition,'perf_counter',lambda:original_clock()+offset[0])
    monkeypatch.setattr(acquisition,'restore_pair_coverage',delayed_restore)
    monkeypatch.setattr(sys,'argv',['continue','--case',str(case),'--old-model',str(old_model),'--model',str(model),
        '--archive',str(archive),'--moments',str(moments),'--output',str(out),'--compute-host','oracle.sns.it',
        '--coefficient-norm-tolerance',str(coefficient_budget),'--workers','2','--target','1e-8','--maximum-new-pairs','1000','--maximum-stages','1'])
    module.main()
    assert (acquisition.NativeResonantProperty,acquisition.symmetry_sectors,verification.symmetry_sectors)==original_hooks
    report=json.loads((out/'verification.json').read_text())
    assert report['verified'] and max(report['unresolved_probability'])<1e-8
    for row in report['summary']:
        assert row['resolved_photons_per_preparation']==pytest.approx(2.,abs=1e-12)
        assert row['resolved_emitted_energy_cm']==pytest.approx(3300.,abs=1e-9)
    assert journal.read_bytes()==original
    assert json.loads((out/'status.json').read_text())['support_stability_qualified'] is False
    acquired_new_support=False
    for path in (out/'bare_parts').glob('part_*.npz'):
        with np.load(path) as z:acquired_new_support|=bool(np.any(z['pairs']>=len(old)))
    assert acquired_new_support
