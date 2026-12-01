import json
from hashlib import sha256
import numpy as np
import pytest
from matrix_trinity.local_xh_protocol import qualify_local_normal_vcd,run_local_normal_vcd_qualification,REQUEST_SCHEMA


def evidence():
    a=dict(hamiltonian_cm=np.diag([0.,1.]),vectors=np.eye(2),energies_cm=np.arange(2.),ground_for_properties=np.array([1.,0.]),electric_images=np.array([[0.,0.,0.],[1.,0.,0.]]),magnetic_images=np.array([[0.,0.,0.],[1j,0.,0.]]),basis_polyad_overlap=np.ones(2))
    for pair in [('x_reference','x_retained'),('radial_origins_coarse','radial_origins_fine'),('basis_origins_coarse','basis_origins_fine'),('basis_ir_coarse','basis_ir_fine'),('basis_vcd_coarse','basis_vcd_fine'),('reference_electric_expected','reference_electric_actual'),('reference_magnetic_expected','reference_magnetic_actual'),('metric_operator_expected','metric_operator_actual'),('harmonic_expected','harmonic_actual')]:
        for key in pair:a[key]=np.ones(2)
    for key in ['response_targeted','response_independent','response_independent_coarse']:a[key]=np.ones(12)
    return a


def test_complete_numerical_evidence_exports_signed_bands():
    r=qualify_local_normal_vcd(evidence());assert r['status']=='qualified';assert len(r['bands'])==1;assert r['bands'][0][2]<0


@pytest.mark.parametrize('key,value',[('x_retained',np.array([1.,2.])),('vectors',np.array([[1.,1.],[0.,0.]])),('energies_cm',np.array([0.,2.])),('ground_for_properties',np.array([0.,1.])),('basis_vcd_coarse',np.array([1.,3.])),('reference_magnetic_actual',-np.ones(2)),('metric_operator_actual',np.array([1.,2.])),('response_targeted',np.ones(12)*.7)])
def test_failed_controls_cannot_be_certified(key,value):
    a=evidence();a[key]=value
    with pytest.raises(ValueError):qualify_local_normal_vcd(a)


def test_missing_and_nonfinite_controls_cannot_pass():
    a=evidence();del a['basis_vcd_fine']
    with pytest.raises(ValueError,match='Missing'):qualify_local_normal_vcd(a)
    a=evidence();a['response_targeted'][0]=np.nan
    with pytest.raises(ValueError,match='finite'):qualify_local_normal_vcd(a)


def test_owner_binds_evidence_and_never_writes_a_failed_result(tmp_path):
    source=tmp_path/'evidence.npz';out=tmp_path/'final.json';a=evidence();a['x_retained']*=2;np.savez(source,**a)
    request=dict(schema=REQUEST_SCHEMA,numerical_evidence=str(source),numerical_evidence_sha256=sha256(source.read_bytes()).hexdigest(),output_path=str(out))
    with pytest.raises(ValueError):run_local_normal_vcd_qualification(request)
    assert not out.exists()
    np.savez(source,**evidence());request['numerical_evidence_sha256']=sha256(source.read_bytes()).hexdigest();run_local_normal_vcd_qualification(request);assert json.loads(out.read_text())['status']=='qualified'


def test_weak_overtone_region_cannot_be_hidden_by_a_strong_fundamental():
    a=evidence();fine=np.array([[100.,100.],[.001,.001]]);coarse=fine.copy();coarse[1]*=1.04
    a['basis_vcd_fine']=fine;a['basis_vcd_coarse']=coarse
    with pytest.raises(ValueError,match='vcd_basis_relative'):qualify_local_normal_vcd(a)
