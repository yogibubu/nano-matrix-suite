from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_et import (
    ExcitedState,
    build_uv_vis_spectrum,
    evaluate_et_point,
    read_et_output_geometry,
    track_excited_states,
    write_et_point_input,
)
from matrix_chem import detect_qm_output_format, read_geometry
from matrix_et.points import _read_et_energy, _read_et_gradient
from matrix_link import QMScanBackend, ScanPoint, run_qm_scan_points


def test_uv_vis_tracks_state_character_and_builds_spectrum():
    reference = (
        ExcitedState("S1", 4.0, 0.2, character=np.asarray([1.0, 0.0])),
        ExcitedState("S2", 5.0, 0.8, character=np.asarray([0.0, 1.0])),
    )
    target = (
        ExcitedState("root-1", 5.1, 0.7, character=np.asarray([0.0, 1.0])),
        ExcitedState("root-2", 4.1, 0.3, character=np.asarray([1.0, 0.0])),
    )

    matches = track_excited_states(reference, target, minimum_overlap=0.99)
    spectrum = build_uv_vis_spectrum(
        target,
        environment={"model": "PCM", "solvent": "water"},
        state_matches=matches,
        uncertainty_ev=(0.05, 0.08),
    )

    assert [(item.reference_state, item.target_state) for item in matches] == [
        ("S1", "root-2"),
        ("S2", "root-1"),
    ]
    assert np.max(spectrum.intensity) == 1.0
    assert spectrum.environment["solvent"] == "water"
    assert spectrum.uncertainty_ev == (0.05, 0.08)


def test_et_output_geometry_reader_uses_the_last_angstrom_block(tmp_path: Path) -> None:
    output = tmp_path / "et.out"
    output.write_text(
        """eT 2.5 - an electronic structure program
   charge: 0
   multiplicity: 1
   Geometry (angstrom)
   ===================
   Atom X Y Z #internal #input
   ===================
   O 0.0 0.0 0.0 1 1
   H 0.0 0.7 0.5 2 2
   H 0.0 -0.7 0.5 3 3
   ===================
   Geometry (angstrom)
   ===================
   Atom X Y Z #internal #input
   ===================
   O 0.0 0.0 0.1 1 1
   H 0.0 0.8 0.6 2 2
   H 0.0 -0.8 0.6 3 3
   ===================
   eT terminated successfully!
""",
        encoding="utf-8",
    )

    geometry = read_et_output_geometry(output)

    assert detect_qm_output_format(output) == "et"
    assert read_geometry(output).source_format == "et_output"
    assert geometry.atoms == ("O", "H", "H")
    np.testing.assert_allclose(
        geometry.coordinates_angstrom,
        [[0.0, 0.0, 0.1], [0.0, 0.8, 0.6], [0.0, -0.8, 0.6]],
    )


def _mock_et(tmp_path: Path) -> Path:
    executable = tmp_path / "mock_et.py"
    executable.write_text(
        """#!/usr/bin/env python3
from pathlib import Path
import struct, sys

BOHR = 0.52917721092
source = Path(sys.argv[1])
lines = source.read_text().splitlines()
geometry = lines.index('- geometry')
coordinates = []
for raw in lines[geometry + 2:]:
    fields = raw.split()
    if len(fields) != 4:
        continue
    coordinates.append([float(value) / BOHR for value in fields[1:]])
energy = 0.5 * sum(value * value for xyz in coordinates for value in xyz)
print(f'Total energy:                {energy:19.12f}')
if any('excited state' in line for line in lines):
    print('  - Summary for excited state calculation:')
    print('     Energy (Hartree):                  0.200000000000')
    print('     Energy (Hartree):                  0.400000000000')
    if '--save-restart-dir' in sys.argv:
        save_root = Path(sys.argv[sys.argv.index('--save-restart-dir') + 1])
        restart = save_root / 'et_restart_files'
        restart.mkdir(parents=True, exist_ok=True)
        swapped = coordinates[0][0] > 0.0
        manifold = (
            ((1, 0.2, (0.0, 1.0)), (2, 0.4, (1.0, 0.0)))
            if swapped else
            ((1, 0.2, (1.0, 0.0)), (2, 0.4, (0.0, 1.0)))
        )
        for state, excitation, vector in manifold:
            target = restart / f'r_singlet_{state:03d}'
            target.write_bytes(struct.pack('<id2d', 2, excitation, *vector))
if any('molecular gradient' in line for line in lines):
    output = ['- Molecular gradient (Hartree/bohr)', '', 'Center x y z', '-' * 70]
    for index, xyz in enumerate(coordinates, start=1):
        output.append(f'{index:4d} X {xyz[0]:17.12f} {xyz[1]:17.12f} {xyz[2]:17.12f}')
    source.with_suffix('.molecular_gradient.out').write_text('\\n'.join(output) + '\\n')
print('eT terminated successfully!')
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


def test_et_writer_requests_only_supported_analytic_gradient(tmp_path: Path) -> None:
    target = write_et_point_input(
        tmp_path / "et.inp",
        ("O", "H", "H"),
        np.asarray([[0.0, 0.0, 0.1], [0.0, 0.7, -0.4], [0.0, -0.7, -0.4]]),
        method="CCSD",
        basis="cc-pVDZ",
        gradient=True,
    )
    text = target.read_text(encoding="utf-8")
    assert "   ccsd" in text
    assert "- cc mean value\n   molecular gradient" in text

    hf = write_et_point_input(
        tmp_path / "hf.inp",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
        method="HF",
        basis="sto-3g",
        gradient=True,
    ).read_text(encoding="utf-8")
    assert "- do\n   ground state" in hf
    assert "- hf mean value\n   molecular gradient" in hf

    cc3 = write_et_point_input(
        tmp_path / "cc3.inp",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
        method="CC3",
        basis="sto-3g",
        gradient=False,
    ).read_text(encoding="utf-8")
    assert "- method\n   hf\n   cc3" in cc3

    with np.testing.assert_raises_regex(ValueError, "analytical gradients"):
        write_et_point_input(
            tmp_path / "cc3-gradient.inp",
            ("H", "H"),
            np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
            method="CC3",
            gradient=True,
        )


def test_et_analytic_and_numerical_gradients_obey_one_link_contract(
    tmp_path: Path,
    authorized_test_calculation_parent,
) -> None:
    del authorized_test_calculation_parent
    executable = _mock_et(tmp_path)
    atoms = ("H", "H")
    coordinates = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.41]])

    analytic = evaluate_et_point(
        tmp_path / "analytic",
        atoms,
        coordinates,
        executable=str(executable),
        gradient_mode="analytic",
    )
    numerical = evaluate_et_point(
        tmp_path / "numerical",
        atoms,
        coordinates,
        executable=str(executable),
        gradient_mode="numerical",
        numerical_step_bohr=2.0e-4,
        numerical_stencil="central",
        workers=2,
    )

    np.testing.assert_allclose(
        numerical.gradient_hartree_per_bohr,
        analytic.gradient_hartree_per_bohr,
        atol=2.0e-8,
    )
    assert numerical.energy_hartree == analytic.energy_hartree
    assert analytic.execution["energy_evaluations"] == 1
    assert analytic.execution["fd_displacements"] == 0
    assert numerical.execution["energy_evaluations"] == 13
    assert numerical.execution["fd_displacements"] == 12


def test_et_writer_and_parsers_support_excited_state_roots(tmp_path: Path) -> None:
    energy_input = write_et_point_input(
        tmp_path / "cc3-s2.inp",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
        method="CC3",
        gradient=False,
        electronic_state=2,
        excited_states=4,
        state_spin="singlet",
        freeze_core=True,
    ).read_text(encoding="utf-8")
    assert "- solver cc es\n   singlet states: 4" in energy_input
    assert "- active space\n   freeze core" in energy_input
    assert "   right eigenvectors" in energy_input
    assert "- do\n   excited state" in energy_input

    gradient_input = write_et_point_input(
        tmp_path / "ccsd-s2-gradient.inp",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
        method="CCSD",
        gradient=True,
        electronic_state=2,
    ).read_text(encoding="utf-8")
    assert "   left eigenvectors" in gradient_input
    assert "- do\n   response" in gradient_input
    assert "- cc response\n   molecular gradient\n   initial states: {2}" in gradient_input

    with np.testing.assert_raises_regex(ValueError, "excited-state"):
        write_et_point_input(
            tmp_path / "cc3-s1-gradient.inp",
            ("H", "H"),
            np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
            method="CC3",
            gradient=True,
            electronic_state=1,
        )

    output = tmp_path / "sample.out"
    output.write_text(
        """Final ground state energy (a.u.): -10.000000000000
  - Summary for excited state calculation:
     Energy (Hartree): 0.100000000000
     Energy (Hartree): 0.250000000000
""",
        encoding="utf-8",
    )
    total, ground, excitation = _read_et_energy(output, electronic_state=2)
    assert total == -9.75
    assert ground == -10.0
    assert excitation == 0.25

    gradient = tmp_path / "sample.molecular_gradient.out"
    gradient.write_text(
        """- Molecular gradient (Hartree/bohr) for state 0
1 X 0.0 0.0 0.0
- Molecular gradient (Hartree/bohr) for state 2
1 X 1.0 2.0 3.0
""",
        encoding="utf-8",
    )
    np.testing.assert_allclose(_read_et_gradient(gradient, electronic_state=2), [[1.0, 2.0, 3.0]])


def test_et_excited_state_numerical_gradient_tracks_selected_total_energy(
    tmp_path: Path,
    authorized_test_calculation_parent,
) -> None:
    del authorized_test_calculation_parent
    executable = _mock_et(tmp_path)
    result = evaluate_et_point(
        tmp_path / "excited-numerical",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.41]]),
        method="CC2",
        executable=str(executable),
        gradient_mode="numerical",
        electronic_state=2,
        excited_states=2,
        numerical_step_bohr=2.0e-4,
        workers=2,
    )
    assert result.electronic_state == 2
    assert result.excitation_energy_hartree == 0.4
    assert result.energy_hartree == result.ground_energy_hartree + 0.4
    assert result.gradient_hartree_per_bohr is not None


def test_link_dispatches_et_backend(
    tmp_path: Path,
    authorized_test_calculation_parent,
) -> None:
    del authorized_test_calculation_parent
    executable = _mock_et(tmp_path)
    xyzin = tmp_path / "h2.xyzin"
    xyzin.write_text("2\nh2\nH 0 0 -0.35\nH 0 0 0.41\n", encoding="utf-8")
    point = ScanPoint(
        index=0,
        displacement=0.0,
        coordinates_angstrom=np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.41]]),
    )

    result = run_qm_scan_points(
        xyzin,
        (point,),
        QMScanBackend(
            name="et",
            method="HF",
            basis="sto-3g",
            executable=str(executable),
            gradient_mode="numerical",
            numerical_gradient_step_bohr=2.0e-4,
            processors=2,
        ),
        run_dir=tmp_path / "link-et",
    )[0]

    assert result.status == "completed"
    assert result.energy_hartree is not None
    assert result.gradient_hartree_per_bohr is None
    assert result.source.startswith("eT HF/sto-3g state=S0 gradient=numerical")
    assert result.execution["energy_evaluations"] == 1
    assert result.execution["fd_displacements"] == 0

    cartesian = run_qm_scan_points(
        xyzin,
        (point,),
        QMScanBackend(
            name="et",
            method="HF",
            basis="sto-3g",
            executable=str(executable),
            gradient_mode="cartesian-numerical",
            numerical_gradient_step_bohr=2.0e-4,
            processors=2,
        ),
        run_dir=tmp_path / "link-et-cartesian-diagnostic",
    )[0]
    assert cartesian.gradient_hartree_per_bohr is not None
    assert cartesian.execution["energy_evaluations"] == 7
    assert cartesian.execution["fd_displacements"] == 6

    excited = run_qm_scan_points(
        xyzin,
        (point,),
        QMScanBackend(
            name="et",
            method="CC2",
            basis="sto-3g",
            executable=str(executable),
            gradient_mode="numerical",
            electronic_state=2,
            excited_states=2,
        ),
        run_dir=tmp_path / "link-et-excited",
    )[0]
    assert excited.status == "completed"
    assert excited.source.startswith("eT CC2/sto-3g state=S2 gradient=numerical")
    assert excited.energy_hartree is not None
    assert excited.execution["state_fingerprint_file"]
    assert excited.execution["state_ids"] == [1, 2]
    assert len(excited.execution["excitation_energies_hartree"]) == 2


def test_link_apoc_follows_character_and_uses_the_matched_root_energy(
    tmp_path: Path,
    authorized_test_calculation_parent,
) -> None:
    del authorized_test_calculation_parent
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        coordinate_model_from_xyzin,
    )

    executable = _mock_et(tmp_path)
    xyzin = tmp_path / "h.xyzin"
    xyzin.write_text("1\nh\nH -0.1 0 0\n", encoding="utf-8")
    model = coordinate_model_from_xyzin(xyzin, kind="cartesian")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "apoc-link",
        coordinate_model=model,
        backend=QMScanBackend(
            name="et",
            method="CC2",
            basis="sto-3g",
            executable=str(executable),
            gradient_mode="numerical",
            electronic_state=1,
            excited_states=2,
        ),
        settings=OptimizerSettings(prefer_analytic_gradient=False),
    )
    initial = service.evaluate(np.zeros(3), tag="initial")
    service.accept_electronic_state(initial)
    candidate = service.evaluate(
        np.asarray([0.2 / 0.52917721092, 0.0, 0.0]),
        tag="crossed",
        realized_coordinates_angstrom=np.asarray([[0.1, 0.0, 0.0]]),
    )

    assert initial.result.execution["selected_electronic_state"] == 1
    assert candidate.result.execution["selected_electronic_state"] == 2
    expected_ground = 0.5 * (0.1 / 0.52917721092) ** 2
    assert candidate.energy_hartree == pytest.approx(expected_ground + 0.4)
    assert candidate.result.execution["state_overlap"] == pytest.approx(1.0)

    ambiguous_archive = tmp_path / "ambiguous_state_fingerprints.npz"
    np.savez_compressed(
        ambiguous_archive,
        state_ids=np.asarray([1, 2]),
        excitation_energies_hartree=np.asarray([0.21, 0.39]),
        vectors=np.asarray([[1.0, 1.0], [1.0, -1.0]]),
        representation=np.asarray(["et-eom-cc-right-amplitudes.v1"]),
    )
    from matrix_link.scan import PointEvaluationResult

    from matrix_apoc import StateContinuityError

    with pytest.raises(StateContinuityError, match="ambiguous assignment"):
        service._follow_electronic_state(
            PointEvaluationResult(
                point_index=99,
                displacement=0.0,
                energy_hartree=expected_ground + 0.21,
                execution={
                    "state_fingerprint_file": str(ambiguous_archive),
                    "ground_energy_hartree": expected_ground,
                },
            )
        )
