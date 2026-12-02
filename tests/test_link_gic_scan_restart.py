"""Restart qualification uses retained geometries, without electronic jobs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import write_xyz
from matrix_link import gic_scan
from matrix_smith.gic_input import evaluate_expressions, read_coordinate_input


@pytest.fixture
def completed_scan(tmp_path, monkeypatch):
    deck = tmp_path / "input.inp"
    deck.write_text("synthetic scan input\n")
    spec = tmp_path / "coordinates.inp"
    spec.write_text("""coordinates version 1
let r = distance(1,2)
scan r from 1 angstrom to 1.1 angstrom points 2 relaxed
end
""")
    atoms = ("O", "H", "H")
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    force_field = tmp_path / "field.json"
    force_field.write_text("original field")
    monkeypatch.setattr(gic_scan, "read_optimization_input", lambda _: SimpleNamespace(
        stationary_point="minimum", coordinates_angstrom=xyz, atoms=atoms,
        initial_hessian_path=None, ellipsoidal_cpcm_path=None, force_field_path=force_field,
    ))
    calls = []

    def optimize(_, *, run_dir, **kwargs):
        point = int((run_dir / "ESALC.SCAN_POINT").read_text())
        final = xyz.copy()
        final[1, 0] = 1. + .1 * (point - 1)
        calls.append(point)
        return SimpleNamespace(converged=True, atoms=atoms,
                               final_coordinates_angstrom=final, final_energy_hartree=-1.)

    monkeypatch.setattr(gic_scan, "run_optimization_input", optimize)
    root = tmp_path / "scan"
    gic_scan.run_gic_scan(deck, spec, root)
    calls.clear()
    return deck, spec, root, calls, force_field


def test_completed_scan_reuses_validated_points(completed_scan):
    deck, spec, root, calls, _ = completed_scan
    original = (root / "points.csv").read_text()
    gic_scan.run_gic_scan(deck, spec, root)
    assert not calls
    assert (root / "points.csv").read_text() == original


@pytest.mark.parametrize("corruption", ["target", "nan", "shape", "actual", "energy"])
def test_restart_rejects_invalid_records_before_reuse(completed_scan, corruption):
    deck, spec, root, calls, _ = completed_scan
    original_manifest = (root / "points.csv").read_bytes()
    path = root / "point-1" / "result.json"
    records = json.loads(path.read_text())
    if corruption == "shape":
        records[0].pop()
    else:
        column, value = {"target": (2, 4.), "nan": (4, float("nan")),
                         "actual": (3, 5.), "energy": (5, float("inf"))}[corruption]
        records[0][column] = value
    path.write_text(json.dumps(records))
    with pytest.raises((ValueError, RuntimeError), match="point|Point"):
        gic_scan.run_gic_scan(deck, spec, root)
    assert not calls
    assert (root / "points.csv").read_bytes() == original_manifest


def test_restart_rechecks_cartesian_constraint(completed_scan):
    deck, spec, root, calls, _ = completed_scan
    write_xyz(root / "point-1" / "final.xyz", ("O", "H", "H"),
              np.array([[0., 0., 0.], [1.2, 0., 0.], [0., 1., 0.]]))
    with pytest.raises(RuntimeError, match="misses target"):
        gic_scan.run_gic_scan(deck, spec, root)
    assert not calls


def test_restart_rejects_changed_force_field(completed_scan):
    deck, spec, root, calls, force_field = completed_scan
    force_field.write_text("changed field")
    with pytest.raises(ValueError, match="different input"):
        gic_scan.run_gic_scan(deck, spec, root)
    assert not calls


def test_periodic_constraint_accepts_equivalent_branch(tmp_path):
    spec = tmp_path / "coordinates.inp"
    spec.write_text("""coordinates version 1
let torsion = dihedral(1,2,3,4)
fix torsion = 180 deg
end
""")
    actions = read_coordinate_input(spec, 4)
    xyz = np.array([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., 0.]])
    angle = evaluate_expressions((actions[0].expression,), xyz)[0][0]
    records = gic_scan._constraint_records(actions, (angle + 2*np.pi,), xyz, -1., 1)
    assert abs(records[0][4]) < 1e-12
