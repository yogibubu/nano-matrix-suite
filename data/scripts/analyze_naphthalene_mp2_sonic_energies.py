"""Convert completed numerical SONIC curvatures into Wilson GF frequencies."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(os.environ.get("MATRIX_SOURCE", "/example/compute-workspace/nano-MATRIX"))
sys.path[:0] = [str(path) for path in sorted((SOURCE / "packages").glob("*/src"))]

from matrix_chem import atomic_mass, read_xyzin_geometry
from matrix_architect import cartesian_hessian_to_internal
from matrix_gaussian.parsers import (
    read_gaussian_log_cartesian_hessian,
    read_gaussian_point_result,
)
from matrix_chem.topology.elements import atomic_number
from matrix_gf import gf_from_acquired_force_constants_and_xyzin
from matrix_link import BOHR_TO_ANGSTROM
from matrix_qm.hessians import HessianInput
from matrix_smith import read_gic_definition_from_xyzin


ROOT = Path(
    "/example/compute-workspace/nano-MATRIX/one-link-jobs/"
    "naphthalene-mp2-sonic-energy-hessian-20260914-correct"
)


def main() -> None:
    source = ROOT / "naphthalene-production-soop.xyzin"
    result_path = ROOT / "numerical-sonic-result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    geometry = read_xyzin_geometry(source)
    numbers = np.asarray([atomic_number(atom) for atom in geometry.atoms], dtype=int)
    masses = np.asarray([atomic_mass(int(number)) for number in numbers], dtype=float)
    coordinates_bohr = np.asarray(geometry.coordinates_angstrom, dtype=float) / BOHR_TO_ANGSTROM
    ncart = coordinates_bohr.size
    numerical_diagonal = np.asarray(
        result["mp2_numerical_diagonal_curvatures_hartree_per_sonic_unit2"],
        dtype=float,
    )
    diagonal_only = np.diag(numerical_diagonal)
    definition = read_gic_definition_from_xyzin(source)
    pbe0_log = (
        ROOT.parent / "naphthalene-pbe0-mp2-frequencies-20260913"
        / "pbe0-def2-svp" / "pbe0-def2-svp.log"
    )
    # The Gaussian archive force constants and gradient are already expressed
    # in the Cartesian input frame used to build this SONIC contract.  Applying
    # a standard-orientation/Kabsch rotation here would rotate the tensors a
    # second time and corrupt the internal-coordinate transformation.
    pbe0_hessian = np.asarray(read_gaussian_log_cartesian_hessian(pbe0_log), dtype=float)
    pbe0_gradient = np.asarray(
        read_gaussian_point_result(pbe0_log).gradient_hartree_per_bohr,
        dtype=float,
    )
    pbe0_internal, _audit = cartesian_hessian_to_internal(
        definition,
        np.asarray(geometry.coordinates_angstrom, dtype=float),
        pbe0_gradient.reshape(-1),
        pbe0_hessian,
    )
    force_constants = np.diag(numerical_diagonal)
    pbe0_diagonal = np.diag(pbe0_internal)
    ratios = np.divide(
        numerical_diagonal,
        pbe0_diagonal,
        out=np.ones_like(numerical_diagonal),
        where=np.abs(pbe0_diagonal) > 1.0e-12,
    )
    for i in range(len(numerical_diagonal)):
        for j in range(i + 1, len(numerical_diagonal)):
            if str(definition.gics[i].irrep) != str(definition.gics[j].irrep):
                continue
            if ratios[i] * ratios[j] > 0.0:
                value = np.sqrt(abs(ratios[i] * ratios[j])) * pbe0_internal[i, j]
            else:
                value = pbe0_internal[i, j]
            force_constants[i, j] = force_constants[j, i] = value
    geometry_input = HessianInput(
        atomic_numbers=numbers,
        cartesian_coordinates_bohr=coordinates_bohr,
        masses_amu=masses,
        cartesian_hessian=np.zeros((ncart, ncart), dtype=float),
        harmonic_frequencies_cm=np.array((), dtype=float),
        source="LINK numerical MP2 SONIC diagonal curvatures",
        provenance={"BACKEND": "gdv", "METHOD": "MP2(FC)", "BASIS": "may-cc-pV(T+d)Z"},
    )
    gf_diagonal = gf_from_acquired_force_constants_and_xyzin(
        diagonal_only,
        geometry_input,
        source,
        block_by_irrep=True,
    )
    gf = gf_from_acquired_force_constants_and_xyzin(
        force_constants,
        geometry_input,
        source,
        block_by_irrep=True,
    )
    payload = {
        "source": str(result_path),
        "protocol": "Wilson GF frequencies from MP2 energy-derived SONIC diagonal curvatures using quadratic three-point internal-coordinate differences",
        "raw_energy_second_derivative_diagonal": numerical_diagonal.tolist(),
        "finite_difference_formula": "quadratic interpolation through (-h_minus, E_minus), (0, E0), (+h_plus, E_plus); valid for nonzero central gradient and unequal steps",
        "off_diagonal_policy": "PBE0 SONIC couplings transferred by diagonal Pulay scaling; no MP2 mixed energies were evaluated",
        "diagnostic_diagonal_only_frequencies_cm-1": np.asarray(gf_diagonal.frequencies_cm, dtype=float).tolist(),
        "frequencies_cm-1": np.asarray(gf.frequencies_cm, dtype=float).tolist(),
        "force_constants_hartree_per_sonic_unit2": force_constants.tolist(),
        "gf_matrix": np.asarray(gf.g_matrix, dtype=float).tolist(),
    }
    output = ROOT / "numerical-sonic-frequencies.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("frequencies_cm-1", " ".join(f"{x:.4f}" for x in gf.frequencies_cm))
    print(f"result={output}")


if __name__ == "__main__":
    main()
