"""Reconstruct glycine ZAFF3 from cached QM Hessians on internal paths.

No electronic calculation is launched. The archived 24-coordinate SMITH
internal basis is explicitly retained, including its modal transformation.
Charges are the frozen PCS2 diagnostic charges, not a new standard charge fit.
"""

from pathlib import Path
import sys, json, pickle, time
from dataclasses import replace, asdict
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for directory in (ROOT / "packages").glob("*/src"):
    sys.path.insert(0, str(directory))
from matrix_architect.asymptotic_pic import (
    asymptotic_pic_bonded_energy_gradient as EG,
    AsymptoticPicFactor,
)
from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
from matrix_architect.native_refinement import native_refinement_catalog
from matrix_architect.native_reference import compile_native_reference_parameter
from matrix_architect.esalci_reconstruction import (
    EsalciHessianStencil,
    esalci_tangent_projection,
    reconstruct_native_from_esalci_hessians,
)
from matrix_chem import (
    BOHR_TO_ANGSTROM as BOHR,
    MolecularGeometry,
    analyze_molecular_symmetry,
    topology_bonds_from_xyzin,
)
from matrix_chem.primitive_coordinates import eval_primitives, primitive_b_matrix
from matrix_chem.primitive_force_field import (
    evaluate_primitive_functional_parameter,
    evaluate_torsion_fourier_parameter,
)
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from matrix_gaussian import read_gaussian_fchk
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator
from benchmarks.trinity_esalci_glycine_d3bj.compare import glycine_definition, MASSES, ATOMS, chart
from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "eg_only_20261015"
SOURCE = ROOT / "benchmarks/trinity_esalci_glycine_d3bj"
CM = 219474.6313705


def current_nonbonded_config():
    """Return the certified Exp-PE topology weights used by the frozen hierarchy."""

    specification = json.loads(
        (ROOT / "docs/reports/architect_glycine_spectral_candidate_20261015.json").read_text()
    )
    config = dict(specification["complete_nonbonded_config"])
    config.update(
        topology_scaling="continuous_erf_paths",
        topology_switch_alpha_per_angstrom=12.0,
        nonbonded_14_scale=1.0,
    )
    return config


class Baseline:
    """Analytic ZAFF2/3 reference with separate covalent and nonbonded terms."""

    def __init__(self, primitives, field):
        self.p, self.f = primitives, field
        self.functions = {v.primitive_type_id: v for v in field.functional_parameters}
        self.torsions = {v.primitive_type_id: v for v in field.torsion_fourier_parameters}
        factors = [
            tuple((i, "native", 1, 1) for i in t.primitive_indices)
            for t in field.retained_couplings
        ]
        self.basis = NativeCorrectionHessianDesign(primitives, field, factors)
        self.coefficients = np.array([t.force_constant for t in field.retained_couplings])
        self.cfg = current_nonbonded_config()
        specification = json.loads(
            (ROOT / "docs/reports/architect_glycine_spectral_candidate_20261015.json").read_text()
        )
        self.charges = np.array(specification["atomic_charges"])
        self.topology = topology_bonds_from_xyzin(PREVIOUS / "glycine.xyzin")

    def nonbonded(self, xyz):
        c = self.cfg
        return nonbonded_cartesian_hessian_components(
            xyz / BOHR,
            np.array([6, 8, 8, 1, 6, 1, 1, 7, 1, 1]),
            self.topology,
            charges=self.charges,
            charge_source="frozen PCS2 diagnostic",
            electrostatic=True,
            uff_vdw=True,
            vdw_model=c["vdw_model"],
            one_four_scale=c["nonbonded_14_scale"],
            vdw_radius_scale=1.0,
            vdw_well_depth_scale=1.0,
            vdw_damping_scale=c["vdw_damping_scale"],
            vdw_damping_exponent=c["vdw_damping_exponent"],
            electrostatic_model=c["electrostatic_model"],
            electrostatic_gaussian_width_scale=c["electrostatic_gaussian_width_scale"],
            topology_scaling=c["topology_scaling"],
            topology_switch_alpha_per_angstrom=c["topology_switch_alpha_per_angstrom"],
        )

    def bonded_hessian(self, xyz):
        p, f, basis = self.p, self.f, self.basis
        values, b = eval_primitives(p, xyz), primitive_b_matrix(p, xyz)
        gq = np.zeros(len(p))
        hq = np.zeros((len(p), len(p)))
        h = basis.value(xyz)[2] @ self.coefficients
        for i, primitive in enumerate(p):
            v, d, dd = (
                evaluate_torsion_fourier_parameter(
                    self.torsions[f.primitive_type_ids[i]], values[i]
                )
                if primitive.kind == "dihedral"
                else evaluate_primitive_functional_parameter(
                    self.functions[f.primitive_type_ids[i]], values[i]
                )
            )
            dg = np.zeros(len(p))
            dg[i] = d
            dh = np.zeros_like(hq)
            dh[i, i] = dd
            lg = np.zeros(len(p))
            lh = np.zeros(len(p))
            exponent = 0.0
            for j in [] if primitive.kind == "bond" else basis.supports[i]:
                alpha = basis.alpha[j]
                delta = values[j] - basis.q0[j]
                exponent -= (alpha * delta) ** 4
                lg[j] = -4 * alpha**4 * delta**3
                lh[j] = -12 * alpha**4 * delta**2
            switch = np.exp(exponent)
            gq += switch * (dg + v * lg)
            hq += switch * (
                dh + np.outer(lg, dg) + np.outer(dg, lg) + v * (np.outer(lg, lg) + np.diag(lh))
            )
        h += b.T @ hq @ b
        for i, primitive in enumerate(p):
            obj = SimpleNamespace(
                function={"bond": "R", "angle": "A", "dihedral": "D", "out_of_plane": "U"}[
                    primitive.kind
                ],
                atoms=tuple(k + 1 for k in primitive.atoms),
            )
            for a, b_, value in analytic_basic_primitive_second_derivative(obj, xyz).entries:
                h[a, b_] += gq[i] * value
        return (h + h.T) / 2

    def __call__(self, xyz):
        nb = self.nonbonded(xyz)
        e, g = EG(self.f, self.p, xyz)
        return SimpleNamespace(
            energy_hartree=e + nb.total_energy,
            gradient_hartree_per_bohr=g * BOHR + nb.total_gradient,
            hessian_hartree_per_bohr2=self.bonded_hessian(xyz) * BOHR**2 + nb.total,
        )


def prepare():
    raw = read_gaussian_fchk(SOURCE / "reference/reference.fchk")
    reference = np.array(raw.cartesian_coordinates_bohr).reshape(-1, 3) * BOHR
    p, f = pickle.load(open(PREVIOUS / "zaff2_reference.pkl", "rb"))
    # Corrections are centered at the full-precision geometry, not rounded XYZ.
    q0 = eval_primitives(p, reference)
    # ZAFF3 radial reference is the inverse-distance fourth jet of ZAFF2,
    # completed to exactly the same library De. No measured F3/F4 is presumed.
    functions = []
    for parameter in f.functional_parameters:
        if parameter.kind != "bond":
            functions.append(parameter)
            continue
        params = dict(parameter.parameters)
        alpha = params["ALPHA"]
        de = params["D"]
        i = parameter.primitive_indices[0]
        r = q0[i]
        exponential = np.exp(-alpha * (r - params["R0"]))
        jet = list(evaluate_primitive_functional_parameter(parameter, r))
        jet += [
            2 * de * alpha**3 * (exponential - 4 * exponential**2),
            2 * de * alpha**4 * (8 * exponential**2 - exponential),
        ]
        functions.append(
            compile_native_reference_parameter(
                parameter.primitive_type_id,
                (i,),
                "stretch",
                r,
                jet,
                dissociation_energy=de,
                library_alpha=alpha,
            )
        )
    base = replace(f, functional_parameters=tuple(functions))
    correction_field = replace(
        f,
        equilibrium_values=q0,
        coupling_reference_values=q0,
        functional_parameters=tuple(functions),
    )
    geometry, b = chart(glycine_definition(reference), reference, MASSES)
    transform = np.load(SOURCE / "quartic_reference_branch_c1_points.npz")[
        "modal_transform_s_per_dimensionless_q"
    ]
    points = ElectronicPoints(OUT, reference / BOHR, ATOMS, allow_new=False)
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=ATOMS, coordinates_angstrom=reference),
        distance_tolerance=1e-8,
        inertia_tolerance=1e-8,
        max_rotation_order=6,
    )
    electronic = SymmetryStencilEvaluator(
        points.evaluate, reference, MASSES, symmetry.operations, tolerance_angstrom=1e-8
    )
    # Populate only saved electronic points; enables exact symmetry reuse whichever
    # member of each pair was originally calculated.
    for xyz, _ in points.cache_geometries:
        electronic(xyz)
    geometries = [reference]
    for k in range(24):
        geometries.extend([geometry(sign * 0.16 * transform[:, k]) * BOHR for sign in (1, -1)])
    qm = [electronic(x) for x in geometries]
    np.savez_compressed(
        OUT / "qm_stencil.npz",
        coordinate_system=np.array("ESALC-I"),
        coordinates=geometries,
        qm_hessians=[
            (v.hessian_hartree_per_bohr2 + v.hessian_hartree_per_bohr2.T) / (2 * BOHR**2)
            for v in qm
        ],
        qm_energies=[v.energy_hartree for v in qm],
        qm_gradients=[v.gradient_hartree_per_bohr for v in qm],
        half_steps=np.full(24, 0.16),
        internal_displacement_transform=transform,
    )
    pickle.dump((p, base, correction_field), open(OUT / "baseline.pkl", "wb"))
    print("PREPARED", len(geometries), "points; symmetry reuse", electronic.reused, flush=True)


def fit():
    started = time.time()
    if not (OUT / "qm_stencil.npz").exists():
        prepare()
    p, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    data = np.load(OUT / "qm_stencil.npz")
    if "coordinate_system" not in data.files or str(data["coordinate_system"]) != "ESALC-I":
        raise ValueError("ZAFF3 fit requires a provenance-certified ESALC-I Hessian stencil")
    baseline = Baseline(p, base)
    if not (OUT / "baseline_hessians.npy").exists():
        rows = []
        for j, x in enumerate(data["coordinates"]):
            rows.append(baseline(x).hessian_hartree_per_bohr2 / BOHR**2)
            if j % 8 == 0:
                print("baseline", j + 1, flush=True)
        np.save(OUT / "baseline_hessians.npy", rows)
    from matrix_architect.native_rank import independent_native_cubic_catalog

    if not (OUT / "complete_cubic_catalog.pkl").exists():
        cubics, rank_info = independent_native_cubic_catalog(p, data["coordinates"][0])
        pickle.dump((cubics, rank_info), open(OUT / "complete_cubic_catalog.pkl", "wb"))
    cubics, rank_info = pickle.load(open(OUT / "complete_cubic_catalog.pkl", "rb"))
    print("CUBIC RESPONSE", rank_info, flush=True)
    from matrix_architect.native_sparse_fit import native_zaff_candidate_powers

    quartics = native_zaff_candidate_powers(
        [v.atoms for v in p], degrees=(4,), maximum_active_primitives=2, require_connected=False
    )
    factors = cubics + tuple(
        tuple(
            AsymptoticPicFactor(
                i,
                "inverse_distance"
                if p[i].kind == "bond"
                else "native"
                if p[i].kind == "angle"
                else "sin",
                power,
            )
            for i, power in enumerate(row)
            if power
        )
        for row in quartics
    )
    extra = native_refinement_catalog(p, periodic_indices=(26, 30), maximum_active_primitives=1)
    factors = tuple(dict.fromkeys(factors + extra))
    three_primitive_cubics = np.array(
        [
            sum(factor.power for factor in term) == 3
            and len({factor.primitive_index for factor in term}) == 3
            for term in factors
        ],
        dtype=bool,
    )
    from matrix_architect.esalci_reconstruction import NativeResidualPointObservations

    obs = np.load(OUT / "point_residuals.npz")
    # The historical 169/47 split was inspected repeatedly during development
    # and is not a blind certificate.  The production refit therefore uses all
    # acquired scan points; the separately acquired off-grid set remains the
    # independent validation gate.
    indices = np.arange(len(obs["coordinates"]))
    observations = NativeResidualPointObservations(
        obs["coordinates"][indices],
        obs["energies"][indices],
        obs["gradients"][indices],
        0.25 / CM,
        0.00025,
    )
    limit = np.load(OUT / "qm_reference_limit.npz")
    centers = np.repeat(data["qm_hessians"][0][None, :, :], 24, axis=0)
    centers[limit["symmetry_breaking_modes"]] += limit["delta_cart_Eh_bohr2"] / BOHR**2
    print("FITTING", len(factors), "rank-selected cubic and pairwise quartic terms", flush=True)
    stencil = EsalciHessianStencil(
        "ESALC-I",
        data["coordinates"],
        data["half_steps"],
        data["qm_hessians"],
        np.load(OUT / "baseline_hessians.npy"),
        centers,
    )
    projection = esalci_tangent_projection(stencil)
    result = reconstruct_native_from_esalci_hessians(
        field,
        p,
        stencil,
        factors,
        odd_tolerance=0.1 / CM,
        even_tolerance=0.5 / CM,
        reference_hessian_tolerance=0.0001,
        relative_rank_cutoff=1e-8,
        truncation_budget=1.0,
        maximum_matrix_bytes=16 * 1024**3,
        point_observations=observations,
        least_squares_driver="gelsy",
        hessian_projection=projection,
        independent_terms_only=True,
        truncation_eligible=three_primitive_cubics,
        maximum_retained_eligible=835,
    )
    report = asdict(result)
    report.pop("corrections")
    report.pop("coefficients")
    report.pop("normalized_term_contributions")
    report.update(
        method="B3LYP-D3BJ/6-31G*",
        qm_jobs_launched=0,
        elapsed_seconds=time.time() - started,
        scope="local Hessian reconstruction; global LAM scans and spectrum checked separately",
        charges="frozen PCS2 diagnostic",
        basis="archived SMITH 24-dimensional internal basis, transformed to its normal modes",
        primitive_count=len(p),
        step_dimensionless=0.16,
        hessian_weighting="actual finite-difference ESALC-I path tangents only",
        odd_tolerance_Eh=0.1 / CM,
        even_tolerance_Eh=0.5 / CM,
        energy_tolerance_cm=0.25,
        gradient_tolerance_Eh_angstrom=0.00025,
        independent_terms_only=True,
        truncation_family="cubic terms on three distinct primitive coordinates",
        truncation_family_candidates=int(np.count_nonzero(three_primitive_cubics)),
        maximum_retained_truncation_family=835,
        scan_points_used_in_fit=len(indices),
        independent_validation="twelve separately acquired off-grid QM points",
    )
    if not result.local_derivatives_pass:
        failed = dict(report)
        (OUT / "rejected_esalci_fit.json").write_text(json.dumps(failed, indent=2) + "\n")
        raise RuntimeError(
            "ESALC-I ZAFF3 reconstruction failed its local derivative gate; "
            "the production field was not overwritten"
        )
    pickle.dump(result, open(OUT / "local_fit.pkl", "wb"))
    (OUT / "local_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    fit()
