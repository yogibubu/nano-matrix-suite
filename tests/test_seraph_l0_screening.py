from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from matrix_chem import Structure, read_xyz_atoms_coords, rotational_constants_MHz
from matrix_seraph import resident_solvent_template


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "benchmarks/seraph/solvator_comparison"
    / "screen_l0_candidates.py"
)
SPEC = importlib.util.spec_from_file_location("seraph_l0_screening", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
GA_SCRIPT = (
    ROOT
    / "benchmarks/seraph/solvator_comparison"
    / "run_sentinel_ga.py"
)
GA_SPEC = importlib.util.spec_from_file_location("seraph_sentinel_ga", GA_SCRIPT)
assert GA_SPEC is not None and GA_SPEC.loader is not None
GA_MODULE = importlib.util.module_from_spec(GA_SPEC)
GA_SPEC.loader.exec_module(GA_MODULE)
OPT_SCRIPT = (
    ROOT
    / "benchmarks/seraph/solvator_comparison"
    / "optimize_l0_candidates.py"
)
OPT_SPEC = importlib.util.spec_from_file_location("seraph_l0_optimization", OPT_SCRIPT)
assert OPT_SPEC is not None and OPT_SPEC.loader is not None
OPT_MODULE = importlib.util.module_from_spec(OPT_SPEC)
OPT_SPEC.loader.exec_module(OPT_MODULE)
L1_PL1_SCRIPT = (
    ROOT
    / "benchmarks/seraph/solvator_comparison"
    / "optimize_l1_refine_pl1.py"
)
L1_PL1_SPEC = importlib.util.spec_from_file_location(
    "seraph_l1_pl1", L1_PL1_SCRIPT
)
assert L1_PL1_SPEC is not None and L1_PL1_SPEC.loader is not None
L1_PL1_MODULE = importlib.util.module_from_spec(L1_PL1_SPEC)
L1_PL1_SPEC.loader.exec_module(L1_PL1_MODULE)
L0_SPECTROSCOPY_SCRIPT = (
    ROOT
    / "benchmarks/seraph/solvator_comparison"
    / "run_l0_frequency_gvpt2.py"
)
L0_SPECTROSCOPY_SPEC = importlib.util.spec_from_file_location(
    "seraph_l0_spectroscopy", L0_SPECTROSCOPY_SCRIPT
)
assert (
    L0_SPECTROSCOPY_SPEC is not None
    and L0_SPECTROSCOPY_SPEC.loader is not None
)
L0_SPECTROSCOPY_MODULE = importlib.util.module_from_spec(
    L0_SPECTROSCOPY_SPEC
)
L0_SPECTROSCOPY_SPEC.loader.exec_module(L0_SPECTROSCOPY_MODULE)


def test_l0_screen_selects_by_l0_energy_without_using_gfnff_order():
    records = [
        {
            "candidate": 1,
            "physical_energy_hartree": -10.0,
            "l0_single_point_energy_hartree": -100.10,
        },
        {
            "candidate": 2,
            "physical_energy_hartree": -11.0,
            "l0_single_point_energy_hartree": -100.30,
        },
        {
            "candidate": 3,
            "physical_energy_hartree": -12.0,
            "l0_single_point_energy_hartree": -100.20,
        },
    ]

    selected = MODULE._select_for_optimization(
        records,
        maximum_count=2,
        energy_window_kcal_mol=None,
    )

    assert [record["candidate"] for record in selected] == [2, 3]
    assert [record["l0_energy_rank"] for record in selected] == [1, 2]
    assert all(record["selected_for_l0_optimization"] for record in selected)


def test_l0_screen_applies_optional_energy_window_after_l0_ranking():
    records = [
        {"candidate": 1, "l0_single_point_energy_hartree": -100.000},
        {"candidate": 2, "l0_single_point_energy_hartree": -99.999},
        {"candidate": 3, "l0_single_point_energy_hartree": -99.980},
    ]

    selected = MODULE._select_for_optimization(
        records,
        maximum_count=None,
        energy_window_kcal_mol=1.0,
    )

    assert [record["candidate"] for record in selected] == [1, 2]
    assert selected[1]["l0_relative_energy_kcal_mol"] == pytest.approx(
        0.6275094740631
    )


def test_l0_screen_has_no_fixed_cardinality_without_resource_ceiling():
    records = [
        {
            "candidate": candidate,
            "l0_single_point_energy_hartree": -100.0 + offset,
        }
        for candidate, offset in enumerate((0.0, 0.001, 0.002, 0.003), start=1)
    ]

    selected = MODULE._select_for_optimization(
        records,
        maximum_count=None,
        energy_window_kcal_mol=2.0,
    )

    assert [record["candidate"] for record in selected] == [1, 2, 3, 4]


def test_l0_screen_can_prepare_equivalent_orca_single_point(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    record = MODULE._prepare_point(
        {"candidate": 3, "xyz": str(xyz)},
        water_count=1,
        source=tmp_path / "records.json",
        output=tmp_path / "screen",
        memory_gb=8,
        threads=4,
        backend="orca",
    )

    text = Path(record["l0_input"]).read_text(encoding="utf-8")
    assert record["l0_backend"] == "orca"
    assert "! PBE0 def2-TZVP D3BJ SP TightSCF" in text
    assert "NoSym" not in text
    assert "%pal nprocs 4 end" in text
    assert "%maxcore 2048" in text
    assert record["screening_geometry_optimized"] is False


def test_l0_optimization_starts_from_selected_untouched_geometry(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    record = OPT_MODULE._prepare(
        {
            "water_count": 1,
            "candidate": 2,
            "source_xyz": str(xyz),
            "l0_single_point_energy_hartree": -76.0,
            "l0_energy_rank": 1,
        },
        tmp_path / "optimization",
        memory_gb=8,
        threads=4,
    )

    text = Path(record["input"]).read_text(encoding="utf-8")
    assert "PBE1PBE/def2TZVP" in text
    assert "EmpiricalDispersion=GD3BJ" in text
    assert "Opt=CalcHFFC" in text
    assert "Tight" not in text
    assert "MaxCycles" not in text
    assert "%chk=l0_opt.chk" in text
    assert record["l0_initial_hessian"] == "CalcHFFC"
    assert record["source_xyz"] == str(xyz)


def test_l1_queue_collapses_l0_duplicates_before_energy_window():
    atoms = ["C", "O", "H", "H"]
    records = [
        {
            "candidate": 1,
            "atoms": atoms,
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.8, 0.4, 0.0],
                [2.8, -0.4, 0.0],
            ],
            "l0_optimized_energy_hartree": -100.0000,
        },
        {
            "candidate": 2,
            "atoms": atoms,
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [2.02, 0.0, 0.0],
                [2.82, -0.4, 0.0],
                [2.82, 0.4, 0.0],
            ],
            "l0_optimized_energy_hartree": -99.9998,
        },
        {
            "candidate": 3,
            "atoms": atoms,
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.8, 0.4, 0.0],
                [4.8, -0.4, 0.0],
            ],
            "l0_optimized_energy_hartree": -99.9900,
        },
    ]

    distinct, selected = OPT_MODULE._select_distinct_for_l1(
        records,
        water_count=1,
        rmsd_threshold_angstrom=0.25,
        energy_window_kcal_mol=5.0,
    )

    assert [record["candidate"] for record in distinct] == [1, 3]
    assert [record["candidate"] for record in selected] == [1]
    assert records[1]["l0_family_representative_candidate"] == 1
    assert records[1]["l0_distinct_minimum"] is False
    assert records[0]["selected_for_l1_prerequisites"] is True
    assert records[2]["l0_distinct_relative_energy_kcal_mol"] == pytest.approx(
        6.275094740631
    )


def test_l0_pipeline_declares_oracle_pl1_after_l1():
    source = Path(OPT_MODULE.__file__).read_text(encoding="utf-8")

    assert '"apply_after": "completed L1 geometry optimization"' in source
    assert '"procedure": "matrix_oracle.refine_l1_geometry"' in source
    assert '"electronic_structure_optimization": False' in source


def test_l1_preparation_uses_exact_level_and_packaged_basis(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    basis = tmp_path / "basis.gbs"
    basis.write_text("H 0\nS 1 1.0\n1.0 1.0\n****\n", encoding="utf-8")
    checkpoint = tmp_path / "l0.chk"
    checkpoint.write_bytes(b"L0 checkpoint")

    record = L1_PL1_MODULE._prepare_l1(
        {
            "water_count": 1,
            "candidate": 2,
            "source_xyz": str(xyz),
            "l1_hessian_checkpoint": str(checkpoint),
            "l1_hessian_source_stage": "L0 harmonic frequencies",
            "l1_hessian_source_water_count": 1,
            "l1_hessian_source_candidate": 2,
        },
        tmp_path / "l1",
        basis_set_file=basis,
        memory_gb=16,
        threads=8,
    )

    text = Path(record["input"]).read_text(encoding="utf-8")
    assert "revDSDPBEP86D3 Gen Pseudo=Read" in text
    assert "Opt=ReadFC Guess=Read Geom=Checkpoint" in text
    assert "NoSymm" not in text
    assert "H 0\nS 1 1.0" in text
    assert Path(record["l1_checkpoint"]).read_bytes() == b"L0 checkpoint"
    assert record["l1_hessian_mode"] == "ReadFC from matching L0 checkpoint"
    assert record["l1_hessian_fallback_reason"] is None
    assert record["l1_method"] == "revDSD-PBEP86-D3BJ/3F12-"


def test_l1_uses_calchffc_when_l0_checkpoint_provenance_mismatches(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    basis = tmp_path / "basis.gbs"
    basis.write_text("H 0\nS 1 1.0\n1.0 1.0\n****\n", encoding="utf-8")
    checkpoint = tmp_path / "other.chk"
    checkpoint.write_bytes(b"wrong candidate")

    record = L1_PL1_MODULE._prepare_l1(
        {
            "water_count": 1,
            "candidate": 2,
            "l1_geometry_source": str(xyz),
            "l1_hessian_checkpoint": str(checkpoint),
            "l1_hessian_source_stage": "L0 harmonic frequencies",
            "l1_hessian_source_water_count": 1,
            "l1_hessian_source_candidate": 3,
        },
        tmp_path / "l1",
        basis_set_file=basis,
        memory_gb=16,
        threads=8,
    )

    text = Path(record["input"]).read_text(encoding="utf-8")
    assert "Opt=CalcHFFC" in text
    assert "ReadFC" not in text
    assert record["l1_hessian_mode"] == "CalcHFFC fallback"
    assert record["l1_hessian_fallback_reason"] == (
        "L0 checkpoint provenance does not match candidate"
    )


def test_harmonic_filter_rejects_nonpositive_l0_frequency(tmp_path):
    workdir = tmp_path / "harmonic"
    workdir.mkdir()
    log = workdir / "gauin.log"
    log.write_text(
        " Frequencies --   -4.0000  25.0000  100.0000\n"
        " Normal termination of Gaussian 16\n",
        encoding="utf-8",
    )
    checkpoint = workdir / "l0.chk"
    checkpoint.write_bytes(b"checkpoint")

    result = L0_SPECTROSCOPY_MODULE._run_harmonic(
        {
            "harmonic_workdir": str(workdir),
            "harmonic_input": str(workdir / "gauin.gjf"),
            "l0_checkpoint": str(checkpoint),
        },
        executable="gdv",
        timeout=1.0,
    )

    assert result["status"] == "rejected"
    assert result["all_harmonic_frequencies_positive"] is False
    assert result["selected_for_l1"] is False


def test_gvpt2_input_computes_the_anharmonic_pes_from_l0_checkpoint(tmp_path):
    path = L0_SPECTROSCOPY_MODULE._write_gvpt2_input(
        tmp_path / "gauin.gjf",
        checkpoint="l0_gvpt2.chk",
        memory_gb=16,
        threads=8,
    )

    text = path.read_text(encoding="utf-8")
    assert "%chk=l0_gvpt2.chk" in text
    assert "Freq=Anharmonic" in text
    assert "ReadFC" not in text
    assert "Geom=AllCheck Guess=TCheck" in text


def test_gas_phase_downstream_scope_keeps_harmonics_but_limits_gvpt2():
    harmonic = [
        {
            "water_count": water_count,
            "candidate": water_count,
            "selected_for_gvpt2": True,
        }
        for water_count in range(1, 6)
    ]

    survivors = L0_SPECTROSCOPY_MODULE._select_gvpt2_survivors(
        harmonic,
        max_downstream_water_count=2,
    )

    assert [record["water_count"] for record in survivors] == [1, 2]
    assert all(record["selected_for_l1"] is True for record in survivors)
    assert all(
        record["l1_selection_stage"] == "positive L0 harmonic minimum"
        for record in survivors
    )
    assert all(
        record.get("downstream_exclusion_reason")
        for record in harmonic
        if record["water_count"] >= 3
    )
    assert all(
        record.get("selected_for_l1") is False
        for record in harmonic
        if record["water_count"] >= 3
    )


def test_pl1_stage_delegates_to_oracle(tmp_path, monkeypatch):
    optimized = tmp_path / "l1.xyz"
    optimized.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    calls = []

    def fake_analyze(source, output, *, source_kind):
        calls.append(("analyze", Path(source), Path(output), source_kind))

    class BackTransformation:
        iterations = 3
        maximum_residual = 1.0e-10

    class Refinement:
        target_count = 4
        rotational_constants_mhz = (10.0, 5.0, 4.0)
        principal_moments_amu_angstrom2 = (1.0, 2.0, 3.0)
        back_transformation = BackTransformation()

    def fake_refine(source, output):
        calls.append(("refine", Path(source), Path(output)))
        return Refinement()

    monkeypatch.setattr(L1_PL1_MODULE, "analyze_structure", fake_analyze)
    monkeypatch.setattr(L1_PL1_MODULE, "refine_l1_geometry", fake_refine)

    result = L1_PL1_MODULE._apply_oracle_pl1(optimized, tmp_path)

    assert [call[0] for call in calls] == ["analyze", "refine"]
    assert result["pl1_owner"] == "ORACLE"
    assert result["pl1_procedure"] == "matrix_oracle.refine_l1_geometry"
    assert result["pl1_target_count"] == 4


def test_multicontact_docking_seeds_experimental_uracil_uw1_family():
    elements, solute, _comment = read_xyz_atoms_coords(
        GA_MODULE._solute_path("uracil")
    )
    solvent = resident_solvent_template("water")
    bounds = np.asarray(
        (
            (-6.0, 6.0),
            (-6.0, 6.0),
            (-4.5, 4.5),
            (-np.pi, np.pi),
            (-np.pi, np.pi),
            (-np.pi, np.pi),
        )
    )
    pool, _scores = GA_MODULE._candidate_pool(
        tuple(elements),
        solute,
        tuple(solvent.elements),
        solvent.coordinates_angstrom,
        1,
        bounds,
        np.random.default_rng(7),
    )
    config = GA_MODULE._feature_config(
        tuple(elements),
        solute,
        1,
        tuple(solvent.elements),
        solvent.coordinates_angstrom,
        hbond_sampling_policy="atomic+ring",
    )
    target = np.asarray((3687.32760, 976.17712, 772.633766))
    errors = []
    for values in pool:
        coordinates = np.vstack(
            (
                solute,
                GA_MODULE._realize(
                    values, solvent.coordinates_angstrom, 1
                ).reshape(-1, 3),
            )
        )
        signature = GA_MODULE._hbond_motif_signature(
            config,
            coordinates,
            solute_atoms=len(solute),
        )
        if (
            "solute-donor:2>solvent-atom" not in signature
            or "solvent-donor>solute-atom:7" not in signature
        ):
            continue
        constants = np.asarray(
            rotational_constants_MHz(
                Structure(
                    list(tuple(elements) + tuple(solvent.elements)),
                    coordinates.tolist(),
                )
            )
        )
        errors.append(float(np.sqrt(np.mean(((constants - target) / target) ** 2))))

    assert errors
    # Validation only: experimental constants are not supplied to docking or GA.
    assert min(errors) < 0.06


def test_formic_water_complementary_fitness_uses_distinct_carbonyl_site():
    elements, solute, _comment = read_xyz_atoms_coords(
        ROOT / "data/lcb26/geometries/PCS2/cis-formic_acid.xyz"
    )
    solvent = resident_solvent_template("water")
    config = GA_MODULE._feature_config(
        tuple(elements),
        solute,
        1,
        tuple(solvent.elements),
        solvent.coordinates_angstrom,
        hbond_sampling_policy="atomic",
        include_shell_coverage=False,
    )
    feature = next(
        item
        for item in config["features"]
        if item["name"] == "solvent-chain-coverage"
    )
    assert {
        interaction["acceptor"]
        for interaction in feature["direct_interactions"]
        if interaction["donor"] >= len(solute)
    } == {2, 3}

def test_motif_signature_retains_experimental_bent_hydrogen_bond():
    angle = np.deg2rad(146.0)
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0 - 1.9 * np.cos(angle), 1.9 * np.sin(angle), 0.0),
        )
    )
    config = {
        "features": [
            {
                "name": "atomic-hydrogen-bond-network",
                "interactions": [
                    {"donor": 0, "hydrogen": 1, "acceptor": 2}
                ],
            }
        ]
    }

    assert GA_MODULE._hbond_motif_signature(
        config, coordinates, solute_atoms=2
    ) == "solute-donor:0>solvent-atom*1"
    assert GA_MODULE._hbond_motif_signature(
        config, coordinates, solute_atoms=2, threshold=0.50
    ) == "NONE"
