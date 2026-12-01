import numpy as np
import pytest
import json

from matrix_engines import BOHR_TO_ANGSTROM, optimize_and_hessian
from matrix_et import run_et_opt_hessian
from matrix_mrcc import run_mrcc_opt_hessian


def test_backend_independent_optimizer_and_hessian_contract():
    def evaluate(coords):
        flat = np.asarray(coords).reshape(-1)
        return float(np.dot(flat, flat)), 2.0 * flat / BOHR_TO_ANGSTROM

    result = optimize_and_hessian(np.array([[1.0, 0.0, 0.0]]), evaluate, max_iterations=20)
    assert result.converged
    assert result.hessian_hartree_per_bohr2.shape == (3, 3)
    assert np.allclose(result.hessian_hartree_per_bohr2, 2.0 * np.eye(3), atol=1.0e-8)
    assert result.manifest_path is None


def test_mrcc_and_et_expose_the_link_sonic_route(tmp_path):
    def evaluate(coords):
        flat = np.asarray(coords).reshape(-1)
        return float(np.dot(flat, flat)), 2.0 * flat / BOHR_TO_ANGSTROM

    for launcher in (run_mrcc_opt_hessian, run_et_opt_hessian):
        result = launcher(
            tmp_path,
            ["H"],
            np.array([[0.2, 0.0, 0.0]]),
            route="link-sonic",
            link_sonic_evaluate=evaluate,
            max_iterations=10,
        )
        assert result.hessian_hartree_per_bohr2.shape == (3, 3)


@pytest.mark.parametrize("launcher_name", ("mrcc", "et"))
def test_link_sonic_route_requires_a_callback(launcher_name):
    launcher = run_mrcc_opt_hessian if launcher_name == "mrcc" else run_et_opt_hessian
    with pytest.raises(ValueError, match=r"LINK\+SONIC"):
        launcher("/tmp/matrix-link-sonic-error", ["H"], np.zeros((1, 3)), route="link-sonic")


def test_manifest_contains_reproducibility_hashes(tmp_path):
    from matrix_engines import write_opt_hessian_manifest

    def evaluate(coords):
        flat = np.asarray(coords).reshape(-1)
        return float(np.dot(flat, flat)), 2.0 * flat / BOHR_TO_ANGSTROM

    result = optimize_and_hessian(np.array([[0.1, 0.0, 0.0]]), evaluate, max_iterations=5)
    manifest = write_opt_hessian_manifest(
        tmp_path, result, backend="test", route="native", settings={"workers": 2}
    )
    payload = __import__("json").loads(manifest.read_text())
    assert payload["schema"] == "matrix.qm.opt_hessian_manifest.v1"
    assert len(payload["result"]["hessian_sha256"]) == 64
    assert payload["settings"]["workers"] == 2


@pytest.mark.parametrize("program", ("MRCC", "eT"))
def test_keymaker_prepares_native_opt_hessian_inputs(tmp_path, program):
    from matrix_chem import write_xyz
    from matrix_gui.keymaker_exploitation import prepare_exploitation_input

    geometry = tmp_path / "h2.xyz"
    write_xyz(geometry, ("H", "H"), np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37))))
    request = tmp_path / f"{program.lower()}-request.json"
    request.write_text(
        json.dumps(
            {
                "inputs": [{"role": "system_geometry", "path": str(geometry)}],
                "options": {
                    "program": program,
                    "optimizer": "native",
                    "request_hessian": True,
                    "cpu_cores": 2,
                    "memory_gb": 4,
                },
            }
        )
    )
    prepared = prepare_exploitation_input(request)
    assert prepared.is_file()
    launch_spec = json.loads((prepared.parent / "launch-spec.json").read_text())
    assert launch_spec["optimizer"] == "native"
    assert launch_spec["program"] == program.casefold()


def test_keymaker_normal_mode_hessian_uses_link_mass_weighted_protocol(tmp_path):
    from matrix_chem import write_xyz
    from matrix_gui.keymaker_exploitation import prepare_exploitation_input
    from matrix_link import NORMAL_MODE_BASIS_PROTOCOL
    from matrix_qm import NormalModesSection, write_normal_modes_section

    geometry = tmp_path / "h2o.xyzin"
    write_xyz(
        geometry,
        ("O", "H", "H"),
        np.asarray(((0.0, 0.0, 0.0), (0.76, 0.58, 0.0), (-0.76, 0.58, 0.0))),
    )
    modes = np.zeros((3, 9))
    modes[0, 0] = 1.0
    modes[1, 4] = 1.0
    modes[2, 8] = 1.0
    write_normal_modes_section(
        geometry,
        NormalModesSection(
            frequencies_cm=(1000.0, 1500.0, 3500.0),
            modes=modes,
            source="unit-test mass-weighted modes",
        ),
    )
    request = tmp_path / "keymaker-normal-modes.json"
    request.write_text(
        json.dumps(
            {
                "inputs": [{"role": "system_geometry", "path": str(geometry)}],
                "options": {
                    "program": "eT",
                    "optimizer": "link",
                    "request_hessian": True,
                    "hessian_displacement_basis": "normal-modes",
                    "normal_mode_source": str(geometry),
                    "cpu_cores": 2,
                    "memory_gb": 4,
                },
            }
        )
    )

    prepared = prepare_exploitation_input(request)
    launch_spec = json.loads((prepared.parent / "launch-spec.json").read_text())

    assert launch_spec["normal_mode_basis_protocol"] == NORMAL_MODE_BASIS_PROTOCOL
