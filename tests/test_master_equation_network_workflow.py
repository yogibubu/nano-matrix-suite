import json
import numpy as np
import pytest
from matrix_kinetics.master_equation import run_request,run_file


def request():
    return dict(schema='matrix.kinetics.master_equation.network_request.v1',mode='numerical_diagnostic',
        energy_reference='zero',temperatures_K=[200,300],pressures_Pa=[0,10],
        wells=[dict(well='A',energy_cm=[50],width_cm=[100],log_counts=[0],included_sectors=['SAM'])],
        product_channels=[dict(well='A',name='P',rates_s1=[2])],
        preparation=dict(population=[1]),analysis=dict(kind='time_evolution',times_s=[0,.1,1]),
        execution=dict(workers=1,cpu_budget=2))

def test_native_vibronic_rates_drive_population_between_electronic_manifolds():
    from matrix_trinity import HarmonicVibronicModel, harmonic_radiative_emission_rate

    model = HarmonicVibronicModel(
        [1000.], [1000.], [[1.]], [0.], 20000., [1., 0., 0.], np.zeros((3, 1))
    )
    vibronic = harmonic_radiative_emission_rate(
        model, temperature_K=1000, maximum_initial_quanta=1, maximum_final_quanta=1
    )
    rate = vibronic["lines"][0]["einstein_A_s1"]
    assert vibronic["lines"][0]["rate_s_1"] < rate
    r = request()
    r["wells"] = [
        dict(well=name, energy_cm=[origin, origin + 1000], width_cm=[1, 1],
             log_counts=[0, 0], included_sectors=["vibration"], kind="levels")
        for name, origin in [("excited", 20000), ("ground", 0)]
    ]
    r["product_channels"] = []
    r["preparation"] = dict(population=[1, 0, 0, 0])
    r["analysis"]["times_s"] = [0, 1 / rate]
    r["radiation"] = [dict(name="vibronic", upper_well="excited", lower_well="ground",
                           vibronic_result=vibronic, upper_levels=[[0], [1]],
                           lower_levels=[[0], [1]])]
    for row in run_request(r)["rows"]:
        assert row["populations"][-1] == pytest.approx(
            [np.exp(-1), 0, 1 - np.exp(-1), 0]
        )
    r["wells"][0]["energy_cm"][0] += 10
    with pytest.raises(ValueError, match="match the kinetic endpoints"):
        run_request(r)


def test_network_time_evolution_stationary_absorption_and_original_tuple_interface():
    r=request();result=run_request(r)
    assert len(result['rows'])==4
    for row in result['rows']:
        np.testing.assert_allclose(np.array(row['populations'])[:,0],np.exp(-2*np.array([0,.1,1])))
        np.testing.assert_allclose(np.array(row['integrated_observables']['P'])[:,0],1-np.exp(-2*np.array([0,.1,1])))
    r['analysis']=dict(kind='stationary');r['source']=[6]
    for row in run_request(r)['rows']:
        assert row['population']==pytest.approx([3]);assert row['sink_flux']==pytest.approx(dict(P=6))
    r.pop('source');r['analysis']=dict(kind='absorption')
    for row in run_request(r)['rows']:
        assert row['probabilities']==pytest.approx(dict(P=1))
        assert row['mean_residence_time_s']==pytest.approx(.5)


def test_network_serial_parallel_identical_and_strict_json(tmp_path):
    r=request();serial=run_request(r);r['execution']['workers']=2
    parallel=run_request(r)
    assert serial['rows']==parallel['rows']
    path=tmp_path/'request.json';output=tmp_path/'result.json'
    path.write_text(json.dumps(r));run_file(path,output)
    assert json.loads(output.read_text())['rows']==serial['rows']

def test_pressure_scan_prepares_molecular_data_once_per_temperature(monkeypatch, tmp_path):
    from matrix_kinetics.master_equation import network_workflow as workflow

    original = workflow._prepare_temperature
    prepared = []

    def track(request, temperature):
        prepared.append(temperature)
        return original(request, temperature)

    monkeypatch.setattr(workflow, "_prepare_temperature", track)
    r = request()
    r["pressures_Pa"] = [0, 1, 10, 100]
    r["execution"]["checkpoint_directory"] = str(tmp_path)
    first = run_request(r)
    assert prepared == r["temperatures_K"]
    assert run_request(r)["rows"] == first["rows"]
    assert prepared == r["temperatures_K"]

@pytest.mark.parametrize("analysis", ["stationary", "time_evolution"])
def test_adaptive_grains_bound_observed_errors(analysis):
    r = request()
    r["temperatures_K"], r["pressures_Pa"] = [250], [0]
    r["wells"][0].update(energy_cm=[5, 15, 25, 35], width_cm=[10]*4, log_counts=[0]*4)
    r["product_channels"] = [
        dict(well="A", name="P", rates_s1=[1., .9, 1.2, 2.]),
        dict(well="A", name="Q", rates_s1=[1., 1.2, 1., 4.]),
    ]
    r["analysis"]["kind"] = analysis
    if analysis == "stationary":
        r["source"] = [.3, .2, .2, .3]
    else:
        r["preparation"] = dict(population=[.3, .2, .2, .3])
    reference = run_request(r)["rows"][0]
    r["analysis"].update(kind="adaptive_" + analysis, absolute_probability_tolerance=.04,
                         max_groups=4)
    if analysis == "stationary":
        r["analysis"]["focus_channel"] = "P"
    reduced = run_request(r)["rows"][0]
    assert reduced["qualified"]
    assert len(reduced["refinement_history"]) > 1
    assert reduced["error_bound"] <= .04
    if analysis == "stationary":
        for name, flux in reference["sink_flux"].items():
            assert abs(reduced["sink_flux"][name] - flux) <= reduced["error_bound"] + 1e-12
    else:
        for name, flux in reference["integrated_observables"].items():
            error = np.max(abs(np.asarray(reduced["integrated_observables"][name]) - flux))
            assert error <= reduced["error_bound"] + 1e-12
    r["analysis"]["max_groups"] = 1
    limited = run_request(r)["rows"][0]
    assert not limited["qualified"]
    assert "sink_flux" not in limited and "integrated_observables" not in limited


def test_network_radiative_observables_and_physical_gate():
    r=request();r['wells'][0].update(kind='levels',energy_cm=[0,100],width_cm=[1,1],log_counts=[0,0])
    r['product_channels']=[];r['preparation']=dict(population=[0,1])
    r['radiation']=[dict(name='photon',well='A',pairs=[[0,1]],einstein_A_s1=[3])]
    for row in run_request(r)['rows']:
        np.testing.assert_allclose(np.array(row['populations'])[:,1],np.exp(-3*np.array([0,.1,1])))
        np.testing.assert_allclose(np.array(row['integrated_observables']['photon:emission'])[:,0],1-np.exp(-3*np.array([0,.1,1])))
    r['mode']='production'
    with pytest.raises(ValueError,match='radiative_rates'):
        run_request(r)


@pytest.mark.parametrize('kind',['chemical_modes','low_eigenvalue'])
def test_network_qualified_single_well_reduction(kind):
    r=request();r['analysis']=dict(kind=kind)
    r['wells'][0].update(energy_cm=[50,150],width_cm=[100,100],log_counts=[0,0])
    r['product_channels'][0]['rates_s1']=[2,2]
    r['thermal_pairs']=[dict(well='A',first_indices=[0],second_indices=[1],rates_s1=[1000])]
    for row in run_request(r)['rows']:
        assert row['valid'];assert row['rates_s1'][0][0]==pytest.approx(-2)
        assert row['product_rates_s1']['P']==pytest.approx([2])


def test_network_rejects_unknown_analysis_and_continuous_absorption_source():
    r=request();r['analysis']['kind']='invented'
    with pytest.raises(ValueError,match='unknown network analysis'):
        run_request(r)
    r['analysis']=dict(kind='absorption');r['source']=[1]
    with pytest.raises(ValueError,match='without continuous injection'):
        run_request(r)


def test_checkpoint_reuses_conditions_and_invalidates_physics(tmp_path,monkeypatch):
    from matrix_kinetics.master_equation import network_workflow as module
    r=request();r['execution']['checkpoint_directory']=str(tmp_path/'cache')
    first=run_request(r);files=list((tmp_path/'cache').glob('*.json'))
    assert len(files)==4
    original=module._calculate_condition
    def forbidden(*args):
        raise AssertionError('completed condition must not be recalculated')
    monkeypatch.setattr(module,'_calculate_condition',forbidden)
    assert run_request(r)['rows']==first['rows']
    r['temperatures_K']=[300]
    assert run_request(r)['rows']==first['rows'][2:]
    r['product_channels'][0]['rates_s1']=[3]
    with pytest.raises(AssertionError,match='must not'):
        run_request(r)
    monkeypatch.setattr(module,'_calculate_condition',original)
    assert run_request(r)['rows']!=first['rows'][2:]
