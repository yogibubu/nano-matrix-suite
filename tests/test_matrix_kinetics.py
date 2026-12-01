from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from matrix_core import has_section, section_content
from matrix_core.cli import main as matrix_main
from matrix_link import write_transition_state_handoff
from matrix_kinetics import (
    KineticSpecies,
    KineticsNetwork,
    ReactionChannel,
    canonical_tst_rate,
    canonical_rate_from_rrkm,
    read_link_transition_state_handoff,
    read_network_manifest,
    read_kinetics_section,
    rrkm_microcanonical_rates,
    run_single_reaction,
    wigner_tunneling_factor,
    write_network_manifest,
)
from matrix_rovib import VibrationalSection, write_dos, write_vibrational_section


def test_kinetics_consumes_only_a_validated_link_ts_handoff(tmp_path):
    geometry = tmp_path / "ts.xyz"
    hessian = tmp_path / "ts.hessian.json"
    irc = tmp_path / "irc.json"
    for path in (geometry, hessian, irc):
        path.write_text("{}\n", encoding="utf-8")
    handoff = write_transition_state_handoff(
        tmp_path / "link-ts.json",
        SimpleNamespace(
            settings=SimpleNamespace(stationary_point="transition_state"),
            converged=True,
            exact_final_hessian=True,
            final_frequencies_cm=(-850.0, 120.0, 240.0),
            final_convergence={"exact_mode_overlap": True},
            irc_verification={
                "schema": "matrix.link.irc_verification.v1",
                "verified": True,
                "endpoints_distinct": True,
            },
            final_cartesian_hessian_path=hessian,
            irc_path=irc,
            summary_path=tmp_path / "optimizer-summary.json",
        ),
        transition_state_id="TS1",
        reactant_id="R",
        product_id="P",
        geometry_path=geometry,
    )

    result = read_link_transition_state_handoff(handoff)

    assert result.transition_state_id == "TS1"
    assert result.imaginary_frequency_cm1 == -850.0
    assert result.provenance["owner"] == "LINK"


def test_rrkm_uses_sum_of_ts_states_over_reactant_density():
    log_one = 0.0
    points = rrkm_microcanonical_rates(
        {0: log_one, 1: log_one, 2: log_one, 3: log_one},
        {0: log_one, 1: log_one, 2: log_one},
        reactant_emin_cm1=0.0,
        reactant_bin_cm1=100.0,
        ts_emin_cm1=0.0,
        ts_bin_cm1=100.0,
        barrier_cm1=100.0,
        path_degeneracy=2.0,
    )

    assert points[0].rate_s1 == 0.0
    assert points[1].rate_s1 == pytest.approx(2.0 * 2.99792458e10 * 100.0)
    assert points[2].rate_s1 == pytest.approx(2.0 * 2.99792458e10 * 100.0 * 2.0)
    assert points[2].log_rho_reactant_per_cm1 == pytest.approx(math.log(0.01))


def test_direct_sum_dos_does_not_prune_using_stale_later_mode_occupations():
    from matrix_rovib import direct_sum_dos

    counts = direct_sum_dos(
        [100.0, 200.0],
        [[0.0, 0.0], [0.0, 0.0]],
        vmax=2,
        emax_cm1=600.0,
        bin_cm1=50.0,
    )

    assert sum(counts.values()) == 9.0


def test_tst_prefactor_degeneracy_barrier_and_wigner_factor():
    temperature = 300.0
    wigner = wigner_tunneling_factor(1000.0, temperature)
    rate = canonical_tst_rate(
        q_reactant=10.0,
        q_transition_state=5.0,
        barrier_cm1=1000.0,
        temperature_K=temperature,
        path_degeneracy=2.0,
        tunneling_factor=wigner,
    )
    assert wigner > 1.0
    assert rate > 0.0
    assert rate == pytest.approx(
        2.0
        * wigner
        * 1.380649e-23
        * temperature
        / 6.62607015e-34
        * 0.5
        * math.exp(-1.438776877 * 1000.0 / temperature),
        rel=1.0e-7,
    )


def test_boltzmann_averaged_rrkm_converges_to_canonical_tst():
    temperature = 1000.0
    bin_cm1 = 1.0
    reactant = {index: 0.0 for index in range(6000)}
    transition_state = {index: 0.0 for index in range(5000)}
    points = rrkm_microcanonical_rates(
        reactant,
        transition_state,
        reactant_emin_cm1=0.0,
        reactant_bin_cm1=bin_cm1,
        ts_emin_cm1=0.0,
        ts_bin_cm1=bin_cm1,
        barrier_cm1=500.0,
    )
    averaged = canonical_rate_from_rrkm(
        points,
        reactant,
        reactant_emin_cm1=0.0,
        reactant_bin_cm1=bin_cm1,
        temperature_K=temperature,
    )
    q_reactant = sum(
        math.exp(-1.438776877 * (index + 0.5) / temperature)
        for index in reactant
    )
    q_ts = sum(
        math.exp(-1.438776877 * (index + 0.5) / temperature)
        for index in transition_state
    )
    tst = canonical_tst_rate(q_reactant, q_ts, 500.0, temperature)

    assert averaged == pytest.approx(tst, rel=5.0e-3)

def test_network_manifest_roundtrip_is_ready_for_multiple_wells_and_channels(tmp_path):
    species = (
        KineticSpecies("W1", "well", tmp_path / "w1.xyzin", tmp_path / "w1.dos", 0.0),
        KineticSpecies("TS1", "transition_state", tmp_path / "ts.xyzin", tmp_path / "ts.dos", 900.0),
        KineticSpecies("W2", "well", tmp_path / "w2.xyzin", tmp_path / "w2.dos", -200.0),
    )
    reactions = (
        ReactionChannel(
            "R1", "W1", "TS1", "W2", 900.0, 1100.0,
            channel_model="capture", rate_unit="cm3 molecule-1 s-1",
            model_parameters={"model": "gorin", "c6": 12.0},
        ),
        ReactionChannel("R1-reverse", "W2", "TS1", "W1", 1100.0, 900.0),
    )
    network = KineticsNetwork("double-well", species, reactions)

    path = write_network_manifest(tmp_path / "network.json", network)
    parsed = read_network_manifest(path)

    assert parsed == network
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["species"]) == 3
    assert len(payload["reactions"]) == 2


def test_single_reaction_pipeline_writes_tst_rrkm_manifest_report_and_section(tmp_path):
    reactant = tmp_path / "reactant.xyzin"
    ts = tmp_path / "ts.xyzin"
    reactant.write_text(
        "1\nreactant\nH 0 0 0\n\n#BASIC\nT_K=300.0\n",
        encoding="utf-8",
    )
    ts.write_text(
        "1\ntransition state\nH 0 0 0\n\n#BASIC\nT_K=300.0\n",
        encoding="utf-8",
    )
    write_vibrational_section(
        reactant,
        VibrationalSection(frequencies_cm1=(100.0, 200.0)),
    )
    write_vibrational_section(
        ts,
        VibrationalSection(n_imag_like=1, frequencies_cm1=(-900.0, 120.0)),
    )
    reactant_dos = write_dos(tmp_path / "reactant.dos", {0: 0.0, 1: math.log(2.0), 2: math.log(3.0)}, 0.0, 100.0)
    ts_dos = write_dos(tmp_path / "ts.dos", {0: 0.0, 1: 0.0, 2: 0.0}, 0.0, 100.0)

    result = run_single_reaction(
        reactant,
        ts,
        reactant_dos=reactant_dos,
        transition_state_dos=ts_dos,
        barrier_cm1=100.0,
        tunneling_model="wigner",
        path_degeneracy=2.0,
        rrkm_csv=tmp_path / "R1.rrkm.csv",
        manifest=tmp_path / "network.json",
        report=tmp_path / "R1.report",
    )

    assert result.k_tst_s1 > 0.0
    assert result.tunneling_factor > 1.0
    assert result.rrkm_csv is not None and result.rrkm_csv.is_file()
    assert result.manifest_path is not None and result.manifest_path.is_file()
    assert result.report_path is not None and result.report_path.is_file()
    assert has_section(reactant, "KINETICS")
    content = section_content(reactant.read_text(encoding="utf-8").splitlines(), "KINETICS")
    assert "MODEL = TST_RRKM" in content
    assert "BARRIER_REFERENCE = zero_point" in content
    assert any(line.startswith("K_TST_S1 =") for line in content)
    parsed = read_kinetics_section(reactant)
    assert parsed.active_reaction_id == "R1"
    assert parsed.barrier_forward_cm1 == 100.0
    assert parsed.k_tst_s1 == pytest.approx(result.k_tst_s1)


def test_single_reaction_cli_runs_shared_pipeline(tmp_path, capsys):
    reactant = tmp_path / "reactant.xyzin"
    ts = tmp_path / "ts.xyzin"
    reactant.write_text("1\nR\nH 0 0 0\n#BASIC\nT_K=300\n", encoding="utf-8")
    ts.write_text("1\nTS\nH 0 0 0\n#BASIC\nT_K=300\n", encoding="utf-8")
    write_vibrational_section(reactant, VibrationalSection(frequencies_cm1=(100.0,)))
    write_vibrational_section(
        ts, VibrationalSection(n_imag_like=1, frequencies_cm1=(-800.0, 120.0))
    )
    reactant_dos = write_dos(tmp_path / "R.dos", {0: 0.0, 1: 0.0}, 0.0, 50.0)
    ts_dos = write_dos(tmp_path / "TS.dos", {0: 0.0, 1: 0.0}, 0.0, 50.0)

    rc = matrix_main(
        [
            "kinetics", "single", str(reactant), str(ts),
            "--reactant-dos", str(reactant_dos), "--ts-dos", str(ts_dos),
            "--barrier-cm1", "500", "--tunneling", "wigner",
        ]
    )

    assert rc == 0
    assert "k_TST=" in capsys.readouterr().out
    assert (tmp_path / "R1.rrkm.csv").is_file()
    assert (tmp_path / "network-1.kinetics.json").is_file()
