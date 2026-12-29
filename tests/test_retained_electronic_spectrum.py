"""Frozen-action import, budget resumption and true audit residuals."""
import hashlib
import json
import numpy as np
import pytest
from matrix_pyscf import retained_spectrum as owner


def retained_request(tmp_path,monkeypatch):
    diagonal=np.array([.08,.12,-.08,-.12]);rhs=np.array([1.,.5,-1.,-.5])
    observable=np.array([2.,1.,2.,1.]);a=np.diag(diagonal)
    frame=dict(mf=None,indices=np.arange(4),full_dimension=4,rhs=rhs,observable=observable,
        diagonal=diagonal,frame_sha256='a'*64,source_sha256='b'*64,metric_error=0,sector=1)
    monkeypatch.setattr(owner,'_frame',lambda request:frame)
    cache=tmp_path/'cache';base=cache/'operator-actions';base.mkdir(parents=True)
    entries=[]
    for k,v in enumerate(np.eye(4)):
        name=f'{k}.npz';w=a@v;np.savez(base/name,vector=v,product=w)
        entries.append(dict(file=name,vector_sha256=owner._digest(v),product_sha256=owner._digest(w)))
    (base/'index.json').write_text(json.dumps(dict(identity={'reference_sha256':'a'*64},entries=entries)))
    energy=1.;z=energy/27.211386245988+.0037j
    alpha=observable@np.linalg.solve(a-z*np.eye(4),rhs)
    imported=tmp_path/'imported';imported.mkdir();files=[]
    for k in range(2):
        path=imported/f'{k}.npz';np.savez(path,vector=np.eye(4)[0],product=a[:,0])
        files.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(cache=str(cache),output=str(tmp_path/'output'),threads=1,axis=0,model={},mode='audit',
        max_products=10,energies_eV=[1.,2.],damping_hartree=.0037,relative_residual_tolerance=1e-7,
        minimum_imaginary_alpha=-1e-6,reference=dict(energy_eV=energy,
            alpha_au=[alpha.real,alpha.imag],relative_tolerance=1e-5),
        retained_action_directories=[dict(path=str(imported),files=files)])


def test_full_space_audit_and_resume_count_duplicate_evaluations(tmp_path,monkeypatch):
    request=retained_request(tmp_path,monkeypatch)
    first=owner.run_retained_spectrum(request)
    assert first['products']==2 and first['total_pairs']==4
    assert first['projected_gates_passed'] and not first['complete']
    assert first['maximum_full_space_residual']<1e-12
    archive=tmp_path/'output'/'actions'
    v=np.eye(4)[0].astype(complex);w=.08*v
    # An empty audit publishes identity.json but no new operator evaluation.
    identity=json.loads((archive/'identity.json').read_text())
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    with owner.ResponseActionArchive(archive,reference_sha256='a'*64,operator_signature=signature,
                                     dimension=4,capacity=10) as saved:
        saved.append(v,w)
    second=owner.run_retained_spectrum(request)
    assert second['products']==3 and not second['complete']
    request['max_products']=2
    with pytest.raises(ValueError,match='Budget'):
        owner.run_retained_spectrum(request)


def test_retained_product_corruption_blocks_before_any_new_action(tmp_path,monkeypatch):
    request=retained_request(tmp_path,monkeypatch)
    path=tmp_path/'imported'/'0.npz';path.write_bytes(path.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        owner.run_retained_spectrum(request)


def test_two_threshold_workflow_retains_both_spectra_and_native_controls(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from pyscf import tdscf
    from matrix_pyscf import full_response
    from matrix_trinity.electronic_spectrum import compare_electronic_spectra
    request=retained_request(tmp_path,monkeypatch)
    a=np.diag([.08,.12,-.08,-.12])
    monkeypatch.setattr(full_response,'cached_full_response_action',
        lambda *args,**kwargs:(lambda v:a@v,np.diag(a),{}))
    monkeypatch.setattr(tdscf.rks,'TDDFT',lambda mf:SimpleNamespace(
        gen_vind=lambda:(lambda v:v@a.T,np.diag(a))))
    request.update(mode='run',mo_cache=str(tmp_path/'mo'),max_blocks=3,
        convergence_comparison=dict(working_residual=1e-5,verification_residual=1e-6,
            observable_relative_tolerance=.001,peak_position_tolerance_eV=.025))
    result=owner.run_retained_spectrum(request,spectrum_comparison=compare_electronic_spectra)
    assert result['complete'] and result['convergence_comparison']['stable']
    assert result['relative_residual_tolerance']==1e-6
    out=tmp_path/'output'
    assert (out/'convergence-working-spectrum.npz').exists()
    assert (out/'convergence-working-native-checks.json').exists()
    assert (out/'convergence-comparison.json').exists()
    # A resumed run retains the working spectrum and advances no SCF state.
    resumed=owner.run_retained_spectrum(request,spectrum_comparison=compare_electronic_spectra)
    assert resumed['complete'] and resumed['products']>result['products']


def test_saved_complete_space_solutions_initialize_without_invented_products(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from pyscf import tdscf
    from matrix_pyscf import full_response
    request=retained_request(tmp_path,monkeypatch)
    (tmp_path/'cache'/'operator-actions'/'index.json').unlink()
    a=np.diag([.08,.12,-.08,-.12]);rhs=np.array([1.,.5,-1.,-.5]);calls=[]
    def native(values):
        calls.append(values.copy());return values@a.T
    monkeypatch.setattr(full_response,'cached_full_response_action',
        lambda *args,**kwargs:(lambda v:a@v,np.diag(a),{}))
    monkeypatch.setattr(tdscf.rks,'TDDFT',lambda mf:SimpleNamespace(
        gen_vind=lambda:(native,np.diag(a))))
    seeds=[];original_bytes={}
    for k,e in enumerate([1.,2.,3.,4.]):
        wave=1239.8419843320026/e;z=e/27.211386245988+.0037j
        v=np.linalg.solve(a-z*np.eye(4),rhs);path=tmp_path/f'seed-{k}.npz'
        np.savez(path,solution=v,wavelength_nm=wave,reference_sha256='a'*64)
        original_bytes[path]=path.read_bytes()
        seeds.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    request.update(mode='run',initial_solutions=seeds,mo_cache=str(tmp_path/'mo'),
                   max_blocks=3,max_products=40)
    result=owner.run_retained_spectrum(request)
    assert result['complete'] and len(calls)==6
    assert all(path.read_bytes()==value for path,value in original_bytes.items())
    owner.run_retained_spectrum(request)
    assert len(calls)==8  # Only final controls; no repeated initial products.
