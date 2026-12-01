import numpy as np
import pytest

from matrix_kinetics.master_equation import (StateMeasure, MasterEquationBuilder,
    association_from_shared_crp, run_request, lump_conformers,pressure_limits)
from matrix_kinetics.master_equation.states import C_CM_S


def request():
    return dict(schema="matrix.kinetics.master_equation.request.v1", mode="numerical_diagnostic", energy_reference="separated reactants",
        temperatures_K=[200,300], pressures_Pa=[0,1000],
        wells=[dict(well="RC",energy_cm=[-50,50,150],width_cm=[100]*3,log_counts=np.log([2,4,8]).tolist(),
                    included_sectors=["SAM","LAM","rotation"])],
        capture=dict(well="RC",crp=[0,1e-12,2e-12],reactant_log_partition_per_cm3=[35,36],
                     partition_energy_reference="separated reactants"),
        product_channels=[dict(well="RC",name="CH",crp=[1e-13,1e-12,3e-12]),
                          dict(well="RC",name="OH",crp=[2e-13,2e-12,1e-12])],
        bath_gases=[dict(name="N2",mass_amu=28,mole_fraction=1.)],
        well_bath_parameters=dict(RC=dict(N2=dict(well_mass_amu=49,collision_diameter_angstrom=4,
                                                   alpha_300_cm=200,alpha_exponent=.85))))


def test_absolute_association_reverse_and_canonical_balance():
    state=StateMeasure("RC",[-50,50],[100,100],np.log([2,4]),"zero",("SAM",))
    rate,incoming,reverse=association_from_shared_crp(state,[0,2e-12],300,reactant_log_partition_per_cm3=30)
    expected=100*C_CM_S*2e-12*np.exp(-1.438776877*50/300-30)
    assert rate == pytest.approx(expected)
    np.testing.assert_allclose(incoming,[0,1])
    assert reverse[1] == pytest.approx(100*C_CM_S*2e-12/4)


def test_complete_pressure_workflow_closes_flux_and_reuses_statistics():
    result=run_request(request())
    assert len(result["rows"])==4
    for row in result["rows"]:
        assert row["flux_closure"] < 1e-8
        assert row["rates_cm3_molecule_s"]["CH"] > 0
        assert sum(row["branching"].values()) == pytest.approx(1,rel=1e-8)
    assert result["rows"][0]["capture_rate_cm3_molecule_s"]==result["rows"][1]["capture_rate_cm3_molecule_s"]


def test_tabulated_joint_collisions_close_flux_and_change_branching():
    from matrix_kinetics.master_equation import bath_collision_frequency, rates_from_crp
    from matrix_kinetics.master_equation.workflow import _bath_templates

    source = request()
    well = source["wells"][0]
    well["J"] = [0, 1, 2]
    source["well_bath_parameters"]["RC"]["N2"] = dict(
        well_mass_amu=49, collision_diameter_angstrom=4, energy_model="tabulated_joint_ej",
        joint_transfer=[
            dict(temperature_K=t, lower_indices=[0, 1], upper_indices=[1, 2],
                 downward_probabilities=[0.2, p])
            for t, p in [(200, 0.3), (300, 0.1)]
        ],
    )
    state = StateMeasure("RC", well["energy_cm"], well["width_cm"], well["log_counts"],
                         source["energy_reference"], tuple(well["included_sectors"]), well["J"])
    result = run_request(source)
    assert "tabulated joint E,J transfer" in result["bath_model"]
    rows = result["rows"]
    for index, (temperature, p) in enumerate([(200, 0.3), (300, 0.1)]):
        collision_frequency = bath_collision_frequency(
            temperature, 1, 1, well_mass_amu=49, bath_mass_amu=28,
            collision_diameter_angstrom=4,
        )
        weights = np.exp(state.thermal_log_weights(temperature))
        expected = np.diag([0.2, p], k=1)
        expected += np.diag(np.array([0.2, p]) * weights[1:] / weights[:-1], k=-1)
        expected -= np.diag(expected.sum(axis=0))
        (_, bath), = _bath_templates(source, [state], temperature)
        np.testing.assert_allclose(bath.operator @ np.eye(3), expected * collision_frequency)
        np.testing.assert_allclose(expected @ weights, 0, atol=1e-15)
        no_bath, at_pressure = rows[2 * index:2 * index + 2]
        _, incoming, reverse = association_from_shared_crp(
            state, source["capture"]["crp"], temperature,
            reactant_log_partition_per_cm3=source["capture"]["reactant_log_partition_per_cm3"][index],
        )
        sinks = {
            channel["name"]: rates_from_crp(state, channel["crp"])
            for channel in source["product_channels"]
        }
        sinks["return_to_reactants"] = reverse
        pressure = at_pressure["pressure_Pa"]
        population = np.linalg.solve(
            np.diag(sum(sinks.values())) - pressure * collision_frequency * expected, incoming,
        )
        for name, rates in sinks.items():
            assert at_pressure["branching"][name] == pytest.approx(rates @ population)
        assert abs(no_bath["branching"]["CH"] - at_pressure["branching"]["CH"]) > .01
        assert at_pressure["flux_closure"] < 1e-8

    source["execution"] = dict(independent_angular_blocks=True)
    with pytest.raises(ValueError, match="couples J blocks"):
        run_request(source)


@pytest.mark.parametrize("lower,upper,probabilities,message", [
    ([0], [1], [0.8], "after detailed balance"),
    ([0, 0], [1, 1], [0.1, 0.1], "must occur once"),
])
def test_tabulated_joint_collisions_reject_invalid_probabilities(lower, upper, probabilities, message):
    from matrix_kinetics.master_equation.collisions import tabulated_joint_bath_operator

    state = StateMeasure("A", [0, 100], [100, 100], np.log([1, 4]), "common", ("SAM",), [0, 1])
    with pytest.raises(ValueError, match=message):
        tabulated_joint_bath_operator(
            state, 300, frequency_s1=10, lower_indices=lower, upper_indices=upper,
            downward_probabilities=probabilities,
        )


@pytest.mark.parametrize("one_temperature", [False, True])
def test_parallel_temperatures_reproduce_serial_rows_and_order(one_temperature):
    source = request()
    if one_temperature:
        source["temperatures_K"] = source["temperatures_K"][:1]
        source["capture"]["reactant_log_partition_per_cm3"] = source["capture"]["reactant_log_partition_per_cm3"][:1]
    serial = run_request(source)
    source["execution"] = dict(workers=2, threads_per_worker=1, cpu_budget=2)
    parallel = run_request(source)
    assert parallel["rows"] == serial["rows"]
    assert parallel["execution"]["workers"] == 2


@pytest.mark.parametrize("settings", [dict(workers=0), dict(workers=True),
    dict(workers=2, threads_per_worker=2, cpu_budget=2), dict(threads_per_worker=0)])
def test_parallel_resource_plan_rejects_invalid_limits(settings):
    source = request(); source["execution"] = settings
    with pytest.raises(ValueError):
        run_request(source)


def test_automatic_resource_plan_avoids_small_task_overhead_and_honours_caps():
    from matrix_kinetics.master_equation.workflow import _execution_plan
    source = request()
    assert _execution_plan(source)['workers'] == 1
    source['execution'] = dict(workers='auto', max_workers=2, cpu_budget=2,
                               minimum_state_conditions_per_worker=1)
    assert _execution_plan(source)['workers'] == 2


def test_parallel_command_line_entry_point(tmp_path):
    import json
    import subprocess
    import sys
    source = request(); source['execution'] = dict(workers=2, cpu_budget=2)
    input_path = tmp_path/'input.json'; output_path = tmp_path/'output.json'
    input_path.write_text(json.dumps(source))
    subprocess.run([sys.executable,'-m','matrix_kinetics.master_equation',str(input_path),str(output_path)],
                   check=True, timeout=30)
    result = json.loads(output_path.read_text())
    assert len(result['rows']) == 4
    assert result['execution']['workers'] == 2


def test_workflow_rejects_reference_and_mixture_mismatch():
    source=request(); source["capture"]["partition_energy_reference"]="different"
    with pytest.raises(ValueError,match="same absolute"):
        run_request(source)
    source=request(); source["bath_gases"][0]["mole_fraction"]=.5
    with pytest.raises(ValueError,match="sum to one"):
        run_request(source)


def test_production_cannot_use_missing_physical_qualifications():
    source=request(); source.pop("mode")
    with pytest.raises(ValueError,match="production input qualification"):
        run_request(source)

def test_radiative_relaxation_competes_with_return_at_zero_pressure():
    source = request()
    source["pressures_Pa"] = [0]
    source["product_channels"] = [
        dict(well="RC", name="product", crp=[1e-12, 0, 0])
    ]
    source["capture"]["crp"] = [0, 1e-12, 0]
    source["radiation"] = [dict(
        well="RC", pairs=[[0, 1]], einstein_A_s1=[2],
        level_energies_cm=[-45, 65], grain_indices=[0, 1],
        level_degeneracies=[1, 2],
    )]
    expected = 1 / (1 + C_CM_S * 100e-12 / 4)
    for row in run_request(source)["rows"]:
        assert row["branching"]["product"] == pytest.approx(expected)
        assert row["branching"]["return_to_reactants"] == pytest.approx(1 - expected)


def test_unreachable_zero_loss_grains_do_not_block_low_pressure_branching():
    state=StateMeasure("RC",[-150,-50,50],[100]*3,np.log([1,2,3]),"zero",("SAM",))
    equation=MasterEquationBuilder([state],300).add_sink("RC","product",[0,0,2]).build()
    result=equation.stationary([0,0,1])
    np.testing.assert_array_equal(result.population,[0,0,.5])
    assert result.active_states==1


def test_exact_conformer_lumping_preserves_counts_and_flux():
    a=StateMeasure("A",[50],[100],np.log([2]),"zero",("SAM",))
    b=StateMeasure("B",[50],[100],np.log([4]),"zero",("SAM",))
    builder=MasterEquationBuilder([a,b],300)
    builder.add_isomerization("A","B",[0],[0],[1e-10])
    builder.add_sink("A","product",[3]).add_sink("B","product",[3])
    reduced=lump_conformers(builder.build(),{"family":["A","B"]},observation_time_s=1)
    assert reduced.qualified
    assert reduced.leakage_norm_s1 < 1e-12
    assert np.exp(reduced.equation.blocks[0].log_counts[0]) == pytest.approx(6)
    assert reduced.equation.generator[0,0] == pytest.approx(-3)
    assert reduced.equation.stationary([1]).sink_flux["product"] == pytest.approx(1)


def test_unequal_chemical_losses_do_not_pass_exact_lumping_bound():
    a=StateMeasure("A",[50],[100],np.log([2]),"zero",("SAM",))
    b=StateMeasure("B",[50],[100],np.log([4]),"zero",("SAM",))
    builder=MasterEquationBuilder([a,b],300)
    builder.add_sink("A","product",[1]).add_sink("B","product",[10])
    reduced=lump_conformers(builder.build(),{"family":["A","B"]},observation_time_s=1,error_budget=.01)
    assert not reduced.qualified
    assert reduced.population_error_bound > .01


def test_low_pressure_limit_matches_master_equation_and_high_limit_keeps_negative_energy():
    source=request()
    well=source['wells'][0]
    channels={c['name']:c['crp'] for c in source['product_channels']}
    limits=pressure_limits(well['energy_cm'],well['width_cm'],source['capture']['crp'],channels,200,
                           reactant_log_partition_per_cm3=35)
    actual=run_request(source)['rows'][0]['rates_cm3_molecule_s']
    for name in channels:
        assert limits['low_pressure_rates_cm3_molecule_s'][name]==pytest.approx(actual[name],rel=1e-12)
    # Below reagent zero only tight channels are open; these states contribute
    # after thermalization and must not be omitted from the high-P integral.
    changed={name:np.array(value,float) for name,value in channels.items()}
    for value in changed.values():
        value[0]=0
    truncated=pressure_limits(well['energy_cm'],well['width_cm'],source['capture']['crp'],changed,200,
                             reactant_log_partition_per_cm3=35)
    assert limits['high_pressure_rates_cm3_molecule_s']['OH']!=pytest.approx(
        truncated['high_pressure_rates_cm3_molecule_s']['OH'],rel=1e-6,abs=0)


def test_request_lennard_jones_and_pair_normalized_providers_close_flux():
    source=request()
    bath=source['well_bath_parameters']['RC']['N2']
    bath.pop('collision_diameter_angstrom')
    bath.update(collision_model='lennard_jones',energy_model='pair_normalized',
        well_sigma_angstrom=4,bath_sigma_angstrom=3.7,well_epsilon_K=250,bath_epsilon_K=90)
    result=run_request(source)
    assert len(result['rows'])==4
    assert max(row['flux_closure'] for row in result['rows'])<1e-8
    bath['collision_model']='unknown'
    with pytest.raises(ValueError,match='frequency model'):
        run_request(source)
