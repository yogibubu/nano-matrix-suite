"""Full LINK/SENTINEL basin-hopping exchange on an analytic LJ3 potential."""

import json
from pathlib import Path
import shlex
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def _analytic_main():
    from matrix_chem import read_xyz_atoms_coords
    from matrix_link.scan import ANGSTROM_TO_BOHR

    _atoms, xyz, _comment = read_xyz_atoms_coords(Path(sys.argv[1]))
    xyz = np.asarray(xyz, dtype=float)
    d = xyz[:, None] - xyz[None, :]
    r2 = np.sum(d * d, axis=-1)
    np.fill_diagonal(r2, np.inf)
    sigma = 2.9 / 2.0 ** (1.0 / 6.0)
    inv6 = (sigma * sigma / r2) ** 3
    energy = 0.02 * np.sum(inv6 * inv6 - inv6)
    gradient = np.sum(
        (0.01 * (-48 * inv6 * inv6 + 24 * inv6) / r2)[:, :, None] * d,
        axis=1,
    )
    Path(sys.argv[2]).write_text(json.dumps({
        "energy_hartree": float(energy),
        "gradient_hartree_per_bohr": (gradient / ANGSTROM_TO_BOHR).ravel().tolist(),
    }))


if __name__ == "__main__":
    _analytic_main()
    raise SystemExit(0)


import pytest
from jsonschema import Draft202012Validator

pytestmark = pytest.mark.usefixtures("authorized_test_calculation_parent")


def _cluster(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections

    source = tmp_path / "cluster.xyz"
    source.write_text("3\nanalytic Ag3 cluster\nAg 0 0 0\nAg 3.3 0 0\nAg 1.3 2.4 0\n")
    target = tmp_path / "cluster.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_validation_section(target)
    write_gicforge_build_sections(target, symmetrize=False)
    return target


def _launch(xyzin, root, config, *, max_cycles=10, resume=False):
    from matrix_link import run_external_driver_loop

    python = shlex.quote(sys.executable)
    driver = f"{python} -m matrix_sentinel.cli {{request}} {{response}} --config {shlex.quote(str(config))}"
    engine = f"{python} {shlex.quote(str(Path(__file__)))} {{xyz}} {{result}} {{index}}"
    return run_external_driver_loop(
        xyzin, run_dir=root, driver_command=driver, engine_command=engine,
        max_cycles=max_cycles, resume=resume, batch_workers=2,
        independent_candidates=True,
    )


def test_complete_basin_hopping_protocol_uses_link_minima_and_resumes(tmp_path):
    xyzin = _cluster(tmp_path)
    config = tmp_path / "basin.json"
    config.write_text(json.dumps({
        "strategy": "basin-hopping", "steps": 1, "walkers": 2,
        "initialization": "reference", "nearest_neighbor_angstrom": 2.9,
        "seed": 31,
        "local_optimizer": {
            "max_steps": 160, "gradient_tolerance": 1e-6,
            "step_tolerance": 1e-5, "energy_tolerance": 1e-10,
        },
    }))
    full = tmp_path / "full"
    result = _launch(xyzin, full, config)
    assert result.status == "complete"
    assert result.completed_point_count == 5
    relaxed = []
    schema = json.loads((ROOT / "docs/specifications/schemas/extensions/link_sentinel_response_v1_1.schema.json").read_text())
    validator = Draft202012Validator(schema)
    for cycle in range(3):
        exchange = json.loads((full / f"cycle_{cycle:04d}/completed_exchange.json").read_text())
        validator.validate(exchange["driver_response"])
        for point in exchange["points"]:
            if not point["point_id"].startswith("bh-"):
                continue
            quench = point["execution"]["local_optimization"]
            assert quench["converged"] is True
            assert point["execution"]["gradient_evaluations"] > 0
            assert abs(point["properties"]["energy_hartree"] + 0.03) < 1e-6
            relaxed.append(point)
    assert len(relaxed) == 4
    state = json.loads((full / "sentinel_state/sampling_strategy.json").read_text())["state"]
    assert len(state["minima"]) == 1  # CYPHER merges the relaxed, equivalent clusters
    assert state["step"] == 2
    split = tmp_path / "split"
    assert _launch(xyzin, split, config, max_cycles=2).status == "continue"
    paused = json.loads((split / "sentinel_state/sampling_strategy.json").read_text())["state"]
    assert paused["step"] == 1 and len(paused["awaiting"]) == 2
    assert paused["minima"]
    assert _launch(xyzin, split, config, resume=True).status == "complete"
    restored = json.loads((split / "sentinel_state/sampling_strategy.json").read_text())["state"]
    assert restored == state


def test_local_minimization_wire_action_is_opt_in():
    from matrix_link.sentinel_protocol import ProtocolValidationError, validate_response

    payload = {
        "schema": "matrix.link.sentinel.response.v1", "protocol_version": "1.1",
        "status": "continue", "next_points": [{
            "point_id": "test", "evaluation_owner": "link", "requested_properties": ["energy"],
            "cartesian_coordinates_angstrom": [[0., 0., 0.], [2.9, 0., 0.], [0., 2.9, 0.]],
            "local_optimization": {},
        }],
    }
    validate_response(payload)
    payload["protocol_version"] = "1.0"
    with pytest.raises(ProtocolValidationError, match="requires protocol 1.1"):
        validate_response(payload)
    payload["protocol_version"] = "1.1"
    payload["next_points"][0]["local_optimization"] = {"max_steps": 1.5}
    with pytest.raises(ProtocolValidationError, match="positive integer"):
        validate_response(payload)


def test_unrelaxed_geometry_cannot_be_consumed_as_a_basin_minimum():
    from matrix_sentinel.driver import _evaluations_from_request

    point = {
        "point_id": "bh-000000-000", "status": "completed",
        "properties": {"energy_hartree": -0.02},
        "cartesian": {"coordinates_angstrom": [[0., 0., 0.]] * 3},
    }
    with pytest.raises(ValueError, match="converged LINK local minimum"):
        _evaluations_from_request({"points": [point]}, config={"strategy": "basin-hopping"})
    point["point_id"] = "reference"
    assert _evaluations_from_request({"points": [point]}, config={"strategy": "basin-hopping"}) == ()


def test_unconverged_link_relaxation_fails_and_preserves_pending_action(tmp_path):
    xyzin = _cluster(tmp_path)
    config = tmp_path / "bounded.json"
    config.write_text(json.dumps({
        "strategy": "bh", "steps": 1, "initialization": "reference",
        "local_optimizer": {"max_steps": 1},
    }))
    root = tmp_path / "unconverged"
    with pytest.raises(RuntimeError, match="local minimum did not converge"):
        _launch(xyzin, root, config)
    checkpoint = json.loads((root / "link_sentinel_checkpoint.json").read_text())
    assert checkpoint["status"] == "running"
    assert checkpoint["pending_points"][0]["local_optimization"] == {"max_steps": 1}
    assert "cartesian_coordinates_angstrom" in checkpoint["pending_points"][0]
    saved = json.loads((root / "sentinel_state/sampling_strategy.json").read_text())["state"]
    assert saved["minima"] == []
