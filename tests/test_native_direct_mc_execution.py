"""Direct MC is an explicit KeyMaker execution profile, with unchanged physics."""
import pytest
from matrix_gaussian.mc_integral_execution import native_direct_mc_route,validate_native_direct_mc_input


@pytest.mark.parametrize('route',[
    '#p CAS(4,3,StateAverage,FullDiag,Conver=6,MaxCycles=6)/Gen Guess=Restart Int=(Grid=199974,NoBasisTransform)',
    '#p CAS(8,7,StateAverage,NoFullDiag,Conver=6,MaxCycles=27)/Gen Charge Guess=Restart IOp(5/105=10,5/106=1)',
])
def test_direct_selection_retains_all_scientific_options(route):
    result=native_direct_mc_route(route)
    assert '5/5=2' in result and '5/19=1' in result
    assert result.replace('5/5=2,5/19=1,','').replace(' IOp(5/5=2,5/19=1)','')==route
    assert native_direct_mc_route(result)==result


@pytest.mark.parametrize('suffix',[
    'IOp(5/19=3)', 'IOp(5/5=0)', 'IOp(5/19=1,5/19=1)',
    'IOp(5/5=2,19=3)',
])
def test_conflicting_or_ambiguous_routes_are_not_silently_overwritten(suffix):
    with pytest.raises(ValueError):native_direct_mc_route('#p CAS(4,3)/Gen '+suffix)


def test_prepared_input_is_validated_without_rewriting(tmp_path):
    path=tmp_path/'gauin.gjf';text='#p CAS(4,3)/Gen IOp(5/5=2,5/19=1)\n\ntest\n\n0 1\nH 0 0 0\n\n'
    path.write_text(text);validate_native_direct_mc_input(path);assert path.read_text()==text
    path.write_text(text.replace('5/19=1','5/19=3'))
    with pytest.raises(ValueError,match='does not select'):validate_native_direct_mc_input(path)


def test_direct_protocol_rejects_reuse_of_an_incore_cas_but_leaves_hf_stages_alone(tmp_path):
    from matrix_qm.multireference_embedding_workflow import _native
    (tmp_path/'gauin.log').write_text('Normal termination of Gaussian DV\n')
    path=tmp_path/'gauin.gjf';path.write_text('#p CAS(4,3)/Gen\n\ntest\n\n0 1\nH 0 0 0\n\n')
    request=dict(keymaker_protocol_id='qm-multireference-embedding.v2')
    with pytest.raises(ValueError,match='does not select'):_native(tmp_path,request,32)
    path.write_text('#p HF/Gen\n\ntest\n\n0 1\nH 0 0 0\n\n')
    _native(tmp_path,request,32)


def test_new_profiles_are_explicit_and_preserve_the_old_protocols():
    import importlib
    from matrix_core import resolve_keymaker_protocol
    for family in ('reference','embedding'):
        old=resolve_keymaker_protocol(f'qm-multireference-{family}.v1')
        new=resolve_keymaker_protocol(f'qm-multireference-{family}.v2')
        assert old.owner_api==new.owner_api
        assert new.payload['dependencies']==[old.protocol_id]
        assert 'direct' in new.payload['backend_policy'].lower()
        assert callable(getattr(importlib.import_module(new.owner_api),new.action))


def test_reference_owner_selects_profile_before_preparing_or_launching(tmp_path,monkeypatch):
    from matrix_qm.multireference_reference_workflow import run_multireference_reference_workflow
    monkeypatch.setattr('socket.getfqdn',lambda:'verified-host')
    request=dict(schema='matrix.qm.multireference_reference_request.v1',authorized_host='verified-host',
        keymaker_protocol_id='qm-multireference-reference.v2',mc_route='#p CAS(4,3)/Gen IOp(5/19=3)')
    with pytest.raises(ValueError,match='conflicting'):run_multireference_reference_workflow(request)
