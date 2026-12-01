#!/usr/bin/env python3
"""Water L1 reference qualification; no production-library modifications."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import re
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gaussian_basis(record):
    """Render the resident may basis without replacing it by aug/cc-pVTZ."""
    lines, count = [], 0
    for number, symbol in ((1, "H"), (8, "O")):
        lines.append(f"{symbol} 0")
        for shell in record["elements"][str(number)]["electron_shells"]:
            momenta = shell["angular_momentum"]
            if len(momenta) != 1:
                raise ValueError("water may basis requires single-angular-momentum shells")
            angular = momenta[0]
            for contraction in shell["coefficients"]:
                pairs = [(exponent, coefficient) for exponent, coefficient in
                         zip(shell["exponents"], contraction, strict=True) if float(coefficient) != 0.]
                if not pairs:
                    raise ValueError("empty basis contraction")
                lines.append(f"{'SPDFGH'[angular]} {len(pairs)} 1.00")
                lines.extend(f" {exponent} {coefficient}" for exponent, coefficient in pairs)
                count += (2 if number == 1 else 1)*(2*angular+1)
        lines.append("****")
    return "\n".join(lines), count


def prepare(output):
    geometry_path = ROOT / "data/lcb26/geometries/PCS2/water.xyz"
    xyz = geometry_path.read_text()
    rows = [line.split() for line in xyz.splitlines()[2:] if line.strip()]
    if [r[0] for r in rows] != ["H", "O", "H"]:
        raise ValueError("unexpected water PCS2 atom ordering")
    basis_path = ROOT / "packages/matrix-link/src/matrix_link/data/basis/may-cc-pVTZ.json"
    population_path = ROOT / "data/lcb26/enriched/PCS2/water.cm5_mayer.json"
    basis, nbasis = gaussian_basis(json.loads(basis_path.read_text()))
    output.mkdir(parents=True, exist_ok=True)
    (output / "water_pcs2.xyz").write_text(xyz)
    (output / "population.json").write_text(population_path.read_text())
    route = "#p MP2(FC)/Gen Freq=NoRaman SCF=(Tight,XQC) Density=Current 5D 7F"
    geometry = "\n".join(" ".join(row) for row in rows)
    (output / "h2o_l1.gjf").write_text(
        "%chk=h2o_l1.chk\n%nprocshared=1\n%mem=2GB\n"+route+
        "\n\nH2O L1 MP2/may-cc-pVTZ at LCB26 PCS2 geometry; frozen core\n\n0 1\n"+
        geometry+"\n\n"+basis+"\n\n")
    record = {"schema": "matrix.benchmark.water_l1_reference.v1",
              "method": "MP2", "basis": "may-cc-pVTZ", "core": "frozen", "route": route,
              "geometry": "LCB26-PCS2 (former LCB25)", "geometry_sha256": sha(geometry_path),
              "geometry_filename": "water_pcs2.xyz",
              "basis_source": str(basis_path.relative_to(ROOT)), "basis_sha256": sha(basis_path),
              "expected_spherical_basis_functions": nbasis,
              "population_source": str(population_path.relative_to(ROOT)),
              "population_sha256": sha(population_path),
              "population_geometry": "same PCS2 geometry; fixed donor values",
              "population_not_recomputed": True, "threads": 1}
    (output / "request.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record, indent=2))


def physical_control(xyzin, config):
    """Independently evaluate fitted native functions, not stored zero gradients."""
    import numpy as np
    from scipy.optimize import minimize
    from matrix_architect.compiler import _load_source, _fit_pic_field, _vibrational_cartesian_basis
    from matrix_chem import (
        BOHR_TO_ANGSTROM as B, SynthonTypingThresholds, CHEMICAL_COUPLING_RELATIONS,
        eval_primitives, primitive_b_matrix, topology_bonds_from_xyzin,
    )
    from matrix_chem.primitive_force_field import (
        evaluate_primitive_functional_parameter, primitive_force_field_bonded_cartesian_gradient,
        _fit_typed_equilibrium_parameters,
    )
    from matrix_zaff.nonbonded import architect_nonbonded_cartesian_hessian_components
    from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative

    source = _load_source(xyzin, config)
    field = _fit_pic_field(source, SynthonTypingThresholds(coupling_relative=0., coupling_absolute=0.,
                          coupling_relations=CHEMICAL_COUPLING_RELATIONS), config)
    if any(p.kind not in {"bond", "angle"} for p in source.primitives):
        raise ValueError("water physical control accepts only bonds and nonlinear angles")
    by_type = {p.primitive_type_id: p for p in field.functional_parameters}
    bonds = topology_bonds_from_xyzin(xyzin)

    def evaluate(xyz):
        q = eval_primitives(source.primitives, xyz)
        energy, gradient, hessian = 0., np.zeros(len(q)), np.zeros((len(q), len(q)))
        for i, type_id in enumerate(field.primitive_type_ids):
            e, g, k = evaluate_primitive_functional_parameter(by_type[type_id], q[i])
            energy += e
            gradient[i] = g
            hessian[i, i] = k
        delta = q-field.typed_equilibrium_values
        for coupling in field.retained_couplings:
            i, j = coupling.primitive_indices
            k = coupling.force_constant
            energy += k*delta[i]*delta[j]
            gradient[i] += k*delta[j]
            gradient[j] += k*delta[i]
            hessian[i, j] += k
            hessian[j, i] += k
        b = primitive_b_matrix(source.primitives, xyz)
        cart_g, cart_h = b.T @ gradient, b.T @ hessian @ b
        for coefficient, primitive in zip(gradient, source.primitives, strict=True):
            definition = SimpleNamespace(function="R" if primitive.kind == "bond" else "A",
                                         atoms=tuple(i+1 for i in primitive.atoms))
            for i, j, value in analytic_basic_primitive_second_derivative(definition, xyz).entries:
                cart_h[i, j] += coefficient*value
        np.testing.assert_allclose(cart_g, primitive_force_field_bonded_cartesian_gradient(
            field, source.primitives, xyz), atol=1e-12)
        nonbonded = architect_nonbonded_cartesian_hessian_components(
            xyz/B, source.atomic_numbers, bonds, charges=source.atomic_charges,
            electrostatic=True, uff_vdw=True, vdw_model=config.vdw_model,
            electrostatic_model=config.electrostatic_model, topology_scaling=config.topology_scaling)
        return (energy+nonbonded.total_energy, cart_g*B+nonbonded.total_gradient,
                cart_h*B**2+nonbonded.total, cart_g*B, nonbonded.total_gradient)

    xyz = source.coordinates_angstrom
    value = evaluate(xyz)
    np.testing.assert_allclose(value[4], source.nonbonded_gradient_bohr, atol=1e-12)
    projection = _vibrational_cartesian_basis(xyz/B)
    target = projection.T @ source.source_hessian_bohr @ projection
    actual = projection.T @ value[2] @ projection
    report = {"realization": "native coupled PIC functional-parameter control of ARCHITECT fit",
              "functional_parameters": [asdict(p) for p in field.functional_parameters],
              "couplings": [asdict(c) for c in field.retained_couplings],
              "total_gradient": value[1].tolist(), "bonded_gradient": value[3].tolist(),
              "explicit_gradient": value[4].tolist(), "total_gradient_max": float(max(abs(value[1]))),
              "projected_hessian_relative_error": float(np.linalg.norm(actual-target)/np.linalg.norm(target)),
              "projected_hessian_eigenvalues": np.linalg.eigvalsh(actual).tolist(),
              "total_hessian": value[2].tolist(), "target_hessian": source.source_hessian_bohr.tolist()}
    report["stationarity_pass"] = report["total_gradient_max"] <= 1e-8
    report["compiler_reported_gradient_max_hartree_per_angstrom"] = field.equilibrium_gradient_max
    b = primitive_b_matrix(source.primitives, xyz)
    harmonic_centers = _fit_typed_equilibrium_parameters(
        source.primitives, field.equilibrium_values, b, field.sparse_typed_hessian,
        field.primitive_types, field.primitive_type_ids, source.nonbonded_gradient_bohr/B)[0]
    off_diagonal = field.sparse_typed_hessian.copy()
    np.fill_diagonal(off_diagonal, 0.)
    predicted_error = B*b.T @ off_diagonal @ (harmonic_centers-field.typed_equilibrium_values)
    report["coupling_center_audit"] = {
        "harmonic_centers_used_by_fit_check": harmonic_centers.tolist(),
        "physical_centers_used_by_runtime": field.typed_equilibrium_values.tolist(),
        "predicted_gradient_error": predicted_error.tolist(),
        "unexplained_gradient_max": float(np.max(abs(value[1]-predicted_error)))}
    probe = xyz+np.sin(np.arange(9).reshape(3, 3))*.003
    analytic = evaluate(probe)
    numerical_g, numerical_h = np.zeros(9), np.zeros((9, 9))
    step = 1e-5
    for i in range(9):
        delta = np.eye(9)[i].reshape(3, 3)*step*B
        plus, minus = evaluate(probe+delta), evaluate(probe-delta)
        numerical_g[i] = (plus[0]-minus[0])/(2*step)
        numerical_h[:, i] = (plus[1]-minus[1])/(2*step)
    report["derivative_validation"] = {
        "energy_to_gradient_max": float(np.max(abs(numerical_g-analytic[1]))),
        "gradient_to_hessian_max": float(np.max(abs(numerical_h-analytic[2])))}
    if max(report["derivative_validation"].values()) > 2e-7:
        raise ValueError("physical analytic derivative validation failed")
    report["optimization"] = []
    for amplitude in (.02, .05, .10):
        start = xyz+amplitude*np.sin(np.arange(9).reshape(3, 3)+amplitude)

        def objective(flat):
            e, g, *_ = evaluate(flat.reshape(3, 3)*B)
            return e, g

        result = minimize(objective, (start/B).ravel(), jac=True, method="BFGS",
                          options={"gtol": 1e-9, "maxiter": 100})
        final_xyz = result.x.reshape(3, 3)*B
        q_error = eval_primitives(source.primitives, final_xyz)-field.equilibrium_values
        report["optimization"].append({"amplitude_angstrom": amplitude, "success": bool(result.success),
                                        "iterations": result.nit, "gradient_max": float(max(abs(result.jac))),
                                        "primitive_target_error": q_error.tolist()})
    return report


def qualify(output):
    import numpy as np
    from threadpoolctl import threadpool_limits, threadpool_info
    from matrix_architect import (
        ZaffBuildConfig, build_zaff_force_field, save_force_field,
        EXACT_TERM_POLICY, HYBRID_PROTECTED_POLICY,
    )
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_oracle import analyze_structure
    from matrix_chem import (
        BOHR_TO_ANGSTROM, read_enriched_xyz, kabsch_align, kabsch_rotation,
        rotate_cartesian_derivatives,
    )
    from matrix_qm import cartesian_hessian_section_from_hessian_input, write_cartesian_hessian_section

    request = json.loads((output / "request.json").read_text())
    population = json.loads((output / "population.json").read_text())
    fchk_path = output / "h2o_l1.fchk"
    fchk = read_gaussian_fchk(fchk_path)
    text = fchk_path.read_text()
    basis_count = int(re.search(r"Number of basis functions\s+I\s+(\d+)", text)[1])
    if basis_count != request["expected_spherical_basis_functions"]:
        raise ValueError("QM basis count differs from resident may-cc-pVTZ")
    if sha(output / "population.json") != request["population_sha256"]:
        raise ValueError("population donor has changed")
    geometry_path = output / request["geometry_filename"]
    if sha(geometry_path) != request["geometry_sha256"]:
        raise ValueError("reference geometry has changed")
    atoms = [row.split()[0] for row in geometry_path.read_text().splitlines()[2:] if row.strip()]
    if atoms != population["atoms"]:
        raise ValueError("population and PCS2 atom ordering mismatch")
    xyz = np.array([[float(v) for v in row.split()[1:4]] for row in
                    geometry_path.read_text().splitlines()[2:] if row.strip()])
    np.testing.assert_allclose(population["coordinates_angstrom"], xyz, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fchk.cartesian_coordinates_bohr.reshape(-1, 3)*BOHR_TO_ANGSTROM,
                               xyz, atol=2e-8, rtol=0)
    charges = tuple(population["cm5_charges_e"])
    orders = tuple((i+1, j+1, population["mayer_bond_orders"][i][j])
                   for i in range(3) for j in range(i+1, 3))
    report = {"schema": "matrix.benchmark.water_l1_architect.v1", "host": platform.node(),
              "request": request, "fchk_sha256": sha(fchk_path),
              "qm_energy_hartree": fchk.total_energy_hartree,
              "qm_gradient_at_pcs2": fchk.cartesian_gradient_hartree_per_bohr.tolist(),
              "qm_gradient_max": float(np.max(np.abs(fchk.cartesian_gradient_hartree_per_bohr))),
              "gaussian_frequencies_cm": fchk.harmonic_frequencies_cm.tolist(),
              "stationarity_target": "zero total gradient at PCS2 geometry, not the nonzero L1 QM gradient",
              "population_charges": list(charges), "population_orders": orders,
              "policies": {}}
    xyzin = output / "water_pcs2.xyzin"
    with threadpool_limits(limits=1):
        report["threadpools"] = threadpool_info()
        analyze_structure(geometry_path, xyzin, report=output / "oracle.json")
        # ORACLE canonicalizes the Cartesian frame. Transport the derivatives,
        # not just the coordinates, and reject any non-rigid geometry change.
        canonical = read_enriched_xyz(xyzin).coordinates_angstrom
        moving = fchk.cartesian_coordinates_bohr.reshape(-1, 3)*BOHR_TO_ANGSTROM
        np.testing.assert_allclose(kabsch_align(moving, canonical), canonical, atol=1e-7, rtol=0)
        rotation = kabsch_rotation(moving, canonical)
        hessian_input = fchk.to_hessian_input()
        gradient, hessian = rotate_cartesian_derivatives(
            fchk.cartesian_gradient_hartree_per_bohr, rotation, hessian_input.cartesian_hessian)
        hessian_input = replace(hessian_input, cartesian_coordinates_bohr=canonical/BOHR_TO_ANGSTROM,
                                cartesian_hessian=hessian)
        write_cartesian_hessian_section(xyzin, cartesian_hessian_section_from_hessian_input(
            hessian_input, source="Gaussian MP2/may-cc-pVTZ PCS2; rigid transport into ORACLE frame"))
        report["frame_rotation"] = rotation.tolist()
        report["qm_gradient_oracle_frame"] = gradient.tolist()
        for name, policy in (("exact", EXACT_TERM_POLICY), ("hybrid", HYBRID_PROTECTED_POLICY)):
            config = ZaffBuildConfig(
                optimize_electrostatic_charges=False, optimize_nonbonded_parameters=False,
                coordinate_chart="sonic", parallel_workers=1, coupling_policy=policy,
                explicit_charge_model="LCB26 PCS2 PBE0/def2-TZVP APOC CM5 (former LCB25)",
                explicit_atomic_charges_e=charges,
                explicit_bond_order_model="LCB26 PCS2 PBE0/def2-TZVP APOC Mayer (former LCB25)",
                explicit_bond_orders=orders)
            field = build_zaff_force_field(xyzin, config=config)
            save_force_field(output / f"water_{name}.zaff.json", field)
            np.testing.assert_allclose(field.metadata["atomic_charges_e"], charges, atol=1e-12, rtol=0)
            report["policies"][name] = {
                "equilibrium_refit": field.metadata["equilibrium_parameter_refit"],
                "zoom_levels": [level.to_dict() for level in field.zoom_levels],
                "selected_basis": field.coordinate_contract["selected_basis"],
                "nonbonded_parameters": field.metadata["nonbonded_parameters"],
            }
            (output / "qualification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            print(name, json.dumps({"stationarity": report["policies"][name]["equilibrium_refit"]["status"],
                                    "zooms": [{"name": z.identifier, "parameters": z.parameter_count,
                                               "couplings": z.coupling_count,
                                               "error": z.relative_l2_eigenvalue_error}
                                              for z in field.zoom_levels]}), flush=True)
        report["physical_control"] = physical_control(xyzin, config)
        report["qualification_pass"] = report["physical_control"]["stationarity_pass"]
        report["library_promoted"] = False
        (output / "qualification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print("physical_control", json.dumps(report["physical_control"]), flush=True)
        if not report["qualification_pass"]:
            raise SystemExit("FAIL: actual physical ZAFF gradient at PCS2 is nonzero; see qualification.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output)
    elif args.qualify:
        qualify(args.output)
    else:
        parser.error("select --prepare or --qualify")


if __name__ == "__main__":
    main()
