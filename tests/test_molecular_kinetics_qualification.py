import pytest
from matrix_kinetics.molecular_qualification import qualify_same_level_rates,SCHEMA,IDENTITIES

def request(component='sam_selection'):
    identity={k:k+'-sha256-bound' for k in IDENTITIES}
    return dict(schema=SCHEMA,component=component,reference_kind='same_level_complete',
        candidate_identity=identity,reference_identity=dict(identity),temperatures_K=[200.,300.],
        reference_temperatures_K=[200.,300.],candidate_rates=[1.01e-19,1.01e-17],
        reference_rates=[1e-19,1e-17],units='cm3 molecule^-1 s^-1',
        numerical_relative_changes={'spatial':[.001,.002]})

def test_selection_pass_does_not_certify_absolute_accuracy():
    r=qualify_same_level_rates(request());assert r['qualified']
    assert not r['absolute_molecular_accuracy_assessed']
    assert not r['general_transferability_established']

def test_scalar_failure_keeps_low_temperature():
    r=request('scalar_reconstruction');r['candidate_rates'][0]=1.317e-19
    out=qualify_same_level_rates(r);assert not out['qualified']
    assert out['failed_temperatures_K']==[200.]

@pytest.mark.parametrize('kind',['experiment','RPMD','unknown'])
def test_wrong_reference_rejected(kind):
    r=request();r['reference_kind']=kind
    with pytest.raises(ValueError):qualify_same_level_rates(r)

@pytest.mark.parametrize('key',IDENTITIES)
def test_changed_same_level_identity_rejected(key):
    r=request();r['reference_identity'][key]='different'
    with pytest.raises(ValueError):qualify_same_level_rates(r)

@pytest.mark.parametrize('bad',[0.,-1.,float('nan'),float('inf')])
def test_invalid_rates_rejected(bad):
    r=request();r['candidate_rates'][0]=bad
    with pytest.raises(ValueError):qualify_same_level_rates(r)

def test_no_interpolation():
    r=request();r['reference_temperatures_K']=[250.,300.]
    with pytest.raises(ValueError):qualify_same_level_rates(r)

def test_numerical_failure_blocks_promotion():
    r=request();r['numerical_relative_changes']['spatial']=[.02,0.]
    out=qualify_same_level_rates(r);assert not out['qualified']

def test_controls_cover_full_temperature_range():
    r=request();r['numerical_relative_changes']['spatial']=[.001]
    with pytest.raises(ValueError):qualify_same_level_rates(r)

def test_keymaker_registration_and_owner_entrypoint():
    from matrix_core import load_keymaker_protocol_library
    from matrix_kinetics.molecular_qualification import run_molecular_qualification
    library=load_keymaker_protocol_library()
    protocol=library.resolve_action('prediction_assignment','kinetics.molecular_qualification')
    assert protocol.protocol_id=='kinetics-molecular-qualification.v1'
    assert protocol.owner_api=='matrix_kinetics.molecular_qualification'
    assert protocol.action=='run_molecular_qualification'
    assert protocol.status=='approved'
    assert run_molecular_qualification(request())['qualified']

def test_overflowing_rate_ratio_rejected():
    r=request();r['candidate_rates'][0]=1e300;r['reference_rates'][0]=1e-300
    with pytest.raises(ValueError):qualify_same_level_rates(r)
