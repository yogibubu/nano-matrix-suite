"""Independent TARS comparisons for algebra, properties and Raman acquisition.

Run with --tars-root pointing to the supplied tars_complete directory.
TARS is a diagnostic reference, never a runtime dependency of TRINITY.
Synthetic fields check formulas and conventions, not molecular accuracy.
"""

from __future__ import annotations
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import sys
import numpy as np


def symmetric(a, axes=None):
    return (a + a.swapaxes(*axes)) / 2


def modal_field(w, f3, f4, g1, g2):
    from matrix_trinity import SonicVPT2Input
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

    gamma = np.sqrt(w * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    return SonicVPT2Input(
        harmonic_sonic=np.diag((w / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=f3 * np.einsum("i,j,k->ijk", gamma, gamma, gamma) / CM_PER_HARTREE,
        quartic_sonic=f4 * np.einsum("i,j,k,l->ijkl", gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        metric_sonic=np.eye(len(w)),
        metric_first_sonic=g1 / scale * np.einsum("i,j,k->ijk", 1 / gamma, 1 / gamma, gamma),
        metric_second_sonic=g2
        / scale
        * np.einsum("i,j,k,l->ijkl", 1 / gamma, 1 / gamma, gamma, gamma),
        pseudopotential_cm=0.0,
    )


def run(tars_root):
    import math

    # Explicit factorial keeps this diagnostic compatible with NumPy 2.
    def sym(a):
        return sum(a.transpose(p) for p in itertools.permutations(range(a.ndim))) / math.factorial(
            a.ndim
        )

    sys.path.insert(0, str(tars_root))
    from tars.vpt2 import anh_x_matrix
    from tars.gvpt2 import make_gvpt2
    from tars.numerics import wfromcm, conv_d34x
    from tars.properties import transition_moments_for_states
    from matrix_trinity import (
        sonic_vpt2_x_diagnostics,
        sonic_vpt2_x_matrix,
        solve_sonic_vpt2,
        solve_sonic_gvpt2,
        SonicPropertyDerivatives,
        sonic_gvpt2_spectrum,
        decode_polarizability_derivatives,
    )
    from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
    from matrix_trinity.gvpt2_spectroscopy import _raman_strength
    from trinity_rovib_tars_check import run as rovib_check

    rng = np.random.default_rng(20261020)
    rows = []
    for n in (2, 3, 4):
        w = np.array([613.0, 1009.0, 1523.0, 2381.0])[:n]
        f3 = sym(rng.normal(size=(n,) * 3) * 3)
        f4 = sym(rng.normal(size=(n,) * 4) * 0.7)
        g1 = symmetric(rng.normal(size=(n,) * 3) * 0.2, (0, 1))
        g2 = symmetric(symmetric(rng.normal(size=(n,) * 4) * 0.1, (0, 1)), (2, 3))
        for sector in ("potential", "kinetic", "combined"):
            zero3 = np.zeros_like(f3)
            zero4 = np.zeros_like(f4)
            a, b = (zero3, zero4) if sector == "kinetic" else (f3, f4)
            c, d = (zero3, zero4) if sector == "potential" else (g1, g2)
            field = modal_field(w, a, b, c, d)
            fw, _m, fa, fb, fc, fd = _modalize_sonic_field(field)
            diag = sonic_vpt2_x_diagnostics(field)
            tx = anh_x_matrix(wfromcm(fw), fa, fb, fc, fd)
            result = solve_sonic_vpt2(field)
            sums = np.zeros((n, n))
            split = np.zeros((n, n))
            for term in diag.contributions:
                sums[term.row, term.column] += term.value_cm
                split[term.row, term.column] += term.potential_cm + term.kinetic_cm + term.mixed_cm
            sums += np.triu(sums, 1).T
            split += np.triu(split, 1).T
            # Independent energies from TARS x coefficients; TRINITY uses explicit intermediate states.
            row = dict(
                modes=n,
                sector=sector,
                terms=len(diag.contributions),
                x_difference_cm=float(np.max(abs(diag.x_matrix_cm - tx))),
                production_difference_cm=float(
                    np.max(abs(sonic_vpt2_x_matrix(field) - diag.x_matrix_cm))
                ),
                sum_difference_cm=float(np.max(abs(sums - diag.x_matrix_cm))),
                split_difference_cm=float(np.max(abs(split - diag.x_matrix_cm))),
            )
            # E(v)=sum w(v+1/2)+sum_{i<=j} x_ij(v_i+1/2)(v_j+1/2).
            # Diagonal contributes 2*x_ii; each off-diagonal contributes x_ij/2.
            fundamentals = fw + 2 * np.diag(tx) + 0.5 * (np.sum(tx, axis=1) - np.diag(tx))
            row["explicit_sum_fundamental_difference_cm"] = float(
                np.max(abs(result.fundamentals_cm - fundamentals))
            )
            row["passes"] = max(row[k] for k in row if k.endswith("difference_cm")) < 1e-6
            rows.append(row)
    properties = []
    for n in (2, 3, 4):
        w = np.array([613.0, 1009.0, 1523.0, 2381.0])[:n]
        f3 = sym(rng.normal(size=(n,) * 3) * 3)
        f4 = sym(rng.normal(size=(n,) * 4) * 0.7)
        zero3 = np.zeros_like(f3)
        zero4 = np.zeros_like(f4)
        for sector in ("electrical", "mechanical", "combined"):
            field = modal_field(
                w,
                zero3 if sector == "electrical" else f3,
                zero4 if sector == "electrical" else f4,
                zero3,
                zero4,
            )
            fw, _m, fa, fb, _c, _d = _modalize_sonic_field(field)
            # Build properties in the actual modal convention used above.
            mu1 = rng.normal(size=(9, n)) * 0.2
            mu2 = np.stack([sym(rng.normal(size=(n, n)) * 0.02) for _ in range(9)])
            mu3 = np.stack([sym(rng.normal(size=(n, n, n)) * 0.01) for _ in range(9)])
            if sector == "mechanical":
                mu2 *= 0
                mu3 *= 0
            dip = SonicPropertyDerivatives(mu1[:3], mu2[:3], mu3[:3])
            pol = SonicPropertyDerivatives(mu1[3:], mu2[3:], mu3[3:])
            result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
            spectrum = sonic_gvpt2_spectrum(result, field=field, dipole=dip, polarizability=pol)
            # TARS property tensors use mass-normal coordinates; invert its conversion explicitly.
            tw = wfromcm(fw)
            mass = []
            for arr in (mu1, mu2, mu3):
                val = arr.copy()
                for inds in itertools.product(range(n), repeat=arr.ndim - 1):
                    indices = tuple(i + 1 for i in inds) + (0,) * (4 - len(inds))
                    val[(slice(None), *inds)] /= conv_d34x(1.0, tw, *indices)
                mass.append(val)
            moments = []
            for sl in (slice(0, 3), slice(3, 6), slice(6, 9)):
                moments.append(
                    transition_moments_for_states(
                        tw, fa, fb, result.states, mass[0][sl], mu2=mass[1][sl], mu3=mass[2][sl]
                    )
                )
            tars = np.concatenate(moments, axis=1)
            # Use the same explicitly recorded polyad transformation for properties only.
            tars = spectrum.polyad_eigenvectors.T @ tars
            ir_t = np.sum(tars[:, :3] ** 2, axis=1)
            ir_m = np.sum(spectrum.dipole_moments_au**2, axis=1)
            ra_t = _raman_strength(tars[:, 3:])
            ra_m = spectrum.raman_strength_ang6
            # _raman_strength includes the atomic-to-Angstrom conversion on both sides.
            keep = np.array([1 <= sum(s) <= 3 for s in result.states])

            def errors(a, b, mask=keep):
                delta = abs(a[mask] - b[mask])
                ref = abs(b[mask])
                strong = ref > 1e-6
                return dict(
                    maximum_absolute=float(max(delta, default=0)),
                    maximum_relative_above_1e_6=float(max(delta[strong] / ref[strong], default=0)),
                )

            properties.append(
                dict(
                    modes=n,
                    sector=sector,
                    transitions=int(keep.sum()),
                    ir_squared_moment=errors(ir_m, ir_t),
                    raman_ang6=errors(ra_m, ra_t),
                    up_to_two_quanta=dict(
                        ir_squared_moment=errors(
                            ir_m, ir_t, np.array([1 <= sum(s) <= 2 for s in result.states])
                        ),
                        raman_ang6=errors(
                            ra_m, ra_t, np.array([1 <= sum(s) <= 2 for s in result.states])
                        ),
                    ),
                    three_quanta=[
                        dict(
                            state=list(state),
                            ir_trinity=float(ir_m[i]),
                            ir_tars=float(ir_t[i]),
                            raman_trinity=float(ra_m[i]),
                            raman_tars=float(ra_t[i]),
                        )
                        for i, state in enumerate(result.states)
                        if sum(state) == 3
                    ],
                )
            )
            if sector == "electrical":
                direct = []
                for state in result.states:
                    if sum(state) != 3:
                        continue
                    inds = tuple(i for i, v in enumerate(state) for _ in range(v))
                    normalization = math.sqrt(8 * math.prod(math.factorial(v) for v in state))
                    exact = mu3[(slice(None), *inds)] / normalization
                    i = result.states.index(state)
                    direct.append(
                        dict(
                            state=list(state),
                            ir_difference=float(abs(ir_m[i] - np.sum(exact[:3] ** 2))),
                            raman_difference=float(abs(ra_m[i] - _raman_strength(exact[3:]))),
                        )
                    )
                properties[-1]["independent_three_quanta_normalization"] = direct
    # Resonant Hamiltonians compare independent closed couplings and complete block spectra.
    polyads = []
    for n in (2, 3, 4):
        w = np.array([613.0, 1219.0, 1523.0, 2381.0])[:n]
        f3 = sym(rng.normal(size=(n,) * 3) * 15)
        f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 60.0
        f4 = sym(rng.normal(size=(n,) * 4) * 0.7)
        g1 = symmetric(rng.normal(size=(n,) * 3) * 0.2, (0, 1))
        g2 = symmetric(symmetric(rng.normal(size=(n,) * 4) * 0.1, (0, 1)), (2, 3))
        field = modal_field(w, f3, f4, g1, g2)
        fw, _m, fa, fb, fc, fd = _modalize_sonic_field(field)
        result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="gdv")
        with redirect_stdout(io.StringIO()):
            tx = anh_x_matrix(wfromcm(fw), fa, fb, fc, fd, xpt2=1)
            reference = make_gvpt2(wfromcm(fw), tx, fa, fb, fc, fd, maxquanta=3, reson="auto")
        lookup = {tuple(state): i for i, state in enumerate(reference["states"])}
        common = [i for i, state in enumerate(result.states) if state in lookup]
        order = [lookup[result.states[i]] for i in common]
        accepted = [r for r in result.resonances if r["decision"] == "accepted"]
        pairs = {frozenset((result.states[r["i"]], result.states[r["j"]])) for r in accepted}
        t_pairs = {
            frozenset((tuple(reference["states"][r["i"]]), tuple(reference["states"][r["j"]])))
            for r in reference["resonances"]
        }
        t_h = reference["hamiltonian"][np.ix_(order, order)]
        m_h = np.diag(result.deperturbed_cm)
        for r in accepted:
            m_h[r["i"], r["j"]] = m_h[r["j"], r["i"]] = r["coupling_cm"]
        polyads.append(
            dict(
                modes=n,
                states=len(result.states),
                selected_edges=len(pairs),
                identical_edges=pairs == t_pairs,
                maximum_hamiltonian_difference_cm=float(
                    np.max(abs(m_h[np.ix_(common, common)] - t_h))
                ),
                maximum_eigenvalue_difference_cm=float(
                    np.max(
                        abs(
                            np.linalg.eigvalsh(m_h[np.ix_(common, common)])
                            - np.linalg.eigvalsh(t_h)
                        )
                    )
                ),
            )
        )

    # Independent eigenvectors and transition moments for an isolated Fermi polyad.
    resonant_properties = []
    for n in (2, 3, 4):
        w = np.array([613.0, 1219.0, 1523.0, 2381.0])[:n]
        f3 = np.zeros((n,) * 3)
        f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 60.0
        z3 = np.zeros_like(f3)
        z4 = np.zeros((n,) * 4)
        field = modal_field(w, f3, z4, z3, z4)
        fw, _m, fa, fb, fc, fd = _modalize_sonic_field(field)
        tw = wfromcm(fw)
        result = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="gdv")
        with redirect_stdout(io.StringIO()):
            reference = make_gvpt2(
                tw,
                anh_x_matrix(tw, fa, fb, fc, fd, xpt2=1),
                fa,
                fb,
                fc,
                fd,
                maxquanta=2,
                reson="auto",
            )
        mu1 = rng.normal(size=(9, n)) * 0.2
        mu2 = np.stack([sym(rng.normal(size=(n, n)) * 0.02) for _ in range(9)])
        mu3 = np.zeros((9, n, n, n))
        spectrum = sonic_gvpt2_spectrum(
            result,
            field=field,
            dipole=SonicPropertyDerivatives(mu1[:3], mu2[:3], mu3[:3]),
            polarizability=SonicPropertyDerivatives(mu1[3:], mu2[3:], mu3[3:]),
        )
        mass = []
        for arr in (mu1, mu2, mu3):
            val = arr.copy()
            for inds in itertools.product(range(n), repeat=arr.ndim - 1):
                indices = tuple(i + 1 for i in inds) + (0,) * (4 - len(inds))
                val[(slice(None), *inds)] /= conv_d34x(1.0, tw, *indices)
            mass.append(val)
        pairs = [(r["i"], r["j"]) for r in reference["resonances"]]
        moments = [
            transition_moments_for_states(
                tw,
                fa,
                fb,
                reference["states"],
                mass[0][sl],
                mu2=mass[1][sl],
                mu3=mass[2][sl],
                resonant_pairs=pairs,
            )
            for sl in (slice(0, 3), slice(3, 6), slice(6, 9))
        ]
        tars = reference["eigenvectors"].T @ np.concatenate(moments, axis=1)
        ti = np.argsort(reference["energies"])
        mi = np.argsort(spectrum.transition_energies_cm)[1:]
        resonant_properties.append(
            dict(
                modes=n,
                transitions=len(mi),
                selected_edges=len(pairs),
                maximum_frequency_difference_cm=float(
                    np.max(abs(spectrum.transition_energies_cm[mi] - reference["energies"][ti]))
                ),
                maximum_ir_squared_moment_difference=float(
                    np.max(
                        abs(
                            np.sum(spectrum.dipole_moments_au[mi] ** 2, axis=1)
                            - np.sum(tars[ti, :3] ** 2, axis=1)
                        )
                    )
                ),
                maximum_raman_difference_ang6=float(
                    np.max(abs(spectrum.raman_strength_ang6[mi] - _raman_strength(tars[ti, 3:])))
                ),
            )
        )

    # Ordering and failure cases use exactly translation-invariant Cartesian data.
    jac = rng.normal(size=(6, 4, 3))
    jac -= jac.mean(axis=1, keepdims=True)
    jac = jac.reshape(6, 12)
    layouts = []
    for name, raw in [("cart-major", jac.T.ravel()), ("component-major", jac.ravel())]:
        result = decode_polarizability_derivatives(raw, 4)
        layouts.append(
            dict(
                input=name,
                chosen=result.layout,
                maximum_error=float(np.max(abs(result.jacobian_au_per_bohr - jac))),
            )
        )
    rejected = []
    for label, raw in [("nonfinite", np.full(72, np.nan)), ("noninvariant", np.ones(72))]:
        try:
            decode_polarizability_derivatives(raw, 4)
        except ValueError:
            rejected.append(label)
    zero = decode_polarizability_derivatives(np.zeros(72), 4)
    # Construct distinct Jacobians that both satisfy the two translation constraints.
    constraint = []
    for layout in ("cart-major", "component-major"):
        for component, axis in itertools.product(range(6), range(3)):
            v = np.zeros((6, 12))
            v[component, axis::3] = 1
            constraint.append(v.T.ravel() if layout == "cart-major" else v.ravel())
    c = np.asarray(constraint)
    raw = rng.normal(size=72)
    raw -= np.linalg.pinv(c) @ (c @ raw)
    try:
        decode_polarizability_derivatives(raw, 4)
    except ValueError as exc:
        if "ambiguous" not in str(exc):
            raise
        rejected.append("ambiguous")
    explicit = decode_polarizability_derivatives(raw, 4, layout="cart-major")
    with redirect_stdout(io.StringIO()):
        rovib = rovib_check()
    sources = {
        str(p.relative_to(tars_root)): sha256(p.read_bytes()).hexdigest()
        for p in sorted((tars_root / "tars").glob("*.py"))
    }
    report = dict(
        scope="synthetic nonresonant algebra, resonant polyads, Cartesian properties and explicit three-quanta normalization",
        tars_sources_sha256=sources,
        algebra=rows,
        cartesian_properties=properties,
        polyads=polyads,
        resonant_properties=resonant_properties,
        raman_acquisition=dict(
            layouts=layouts,
            rejected=rejected,
            zero_equivalent=zero.equivalent_layouts,
            explicit_ambiguous_choice=explicit.layout,
        ),
        rovibrational=rovib,
    )
    report["algebra_and_acquisition_pass"] = (
        all(r["passes"] for r in rows)
        and len(rejected) == 3
        and zero.equivalent_layouts
        and all(r["maximum_error"] == 0 for r in layouts)
    )
    report["property_comparison_pass"] = all(
        r["up_to_two_quanta"][name]["maximum_absolute"] < 1e-10
        and r["up_to_two_quanta"][name]["maximum_relative_above_1e_6"] < 1e-8
        for r in properties
        for name in ("ir_squared_moment", "raman_ang6")
    )
    report["polyad_comparison_pass"] = all(
        r["identical_edges"]
        and r["selected_edges"] > 0
        and r["maximum_hamiltonian_difference_cm"] < 1e-6
        and r["maximum_eigenvalue_difference_cm"] < 1e-6
        for r in polyads
    )
    report["independent_three_quanta_pass"] = all(
        max(r["ir_difference"], r["raman_difference"]) < 1e-10
        for case in properties
        for r in case.get("independent_three_quanta_normalization", [])
    )
    report["tars_three_quanta_limitation"] = (
        "TARS comp_0_p_3quanta normalizes repeated modes using only delta_ij and delta_ik. "
        "Its state mapper places the singly excited mode first for |1_i,2_j>. "
        "The missing delta_jk produces a factor sqrt(2) in the electrical moment "
        "(factor 2 in strength). Independent normalized oscillator elements confirm TRINITY. "
        "All three-quanta numerical differences are retained above; TARS is unchanged."
    )
    report["resonant_property_comparison_pass"] = all(
        r["selected_edges"] > 0
        and r["maximum_frequency_difference_cm"] < 1e-6
        and r["maximum_ir_squared_moment_difference"] < 1e-10
        and r["maximum_raman_difference_ang6"] < 1e-10
        for r in resonant_properties
    )
    report["passes"] = all(
        report[k]
        for k in (
            "algebra_and_acquisition_pass",
            "property_comparison_pass",
            "polyad_comparison_pass",
            "independent_three_quanta_pass",
            "resonant_property_comparison_pass",
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tars-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.tars_root.resolve())
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passes"]:
        raise SystemExit("independent comparison failed")
