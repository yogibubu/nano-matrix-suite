"""Evaluate common-reference hot-band probabilities from a saved scaled PES fit.

Assignments and source frequencies come from saved input artifacts. No named
molecular mode or fitted coefficient enters the solver implementation.
"""

import argparse
import json
import pickle
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.spectroscopic_inference import (
    transform_property_derivatives,
    assigned_matrix_result,
    SelectedTransitionWorkspace,
    electric_dipole_rates,
    project_property_representation,
    assigned_columns,
)
from matrix_trinity.transition_inference_statistics import transport_result_eigenframes
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.targeted_polyads import _encode


class ScaledTransitionEvaluation:
    def __init__(self, fit_directory, output):
        self.base = Path(fit_directory)
        self.out = Path(output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.summary = json.loads((self.base / "fit_summary.json").read_text())
        self.request = self.summary["request"]
        self.ev = pickle.loads(Path(self.request["compiled_evaluator"]).read_bytes())
        self.theta = np.asarray(self.summary["selected"]["log_frequency_scales"])
        self.data = dict(np.load(self.request["source_field"]))
        self.seed = json.loads((self.base / "assignment_seed.json").read_text())
        self.targets = {tuple(t["target"]): np.asarray(t["column"]) for t in self.seed["targets"]}
        self.assignments = json.loads(Path(self.request["source_assignments"]).read_text())
        self.active = np.asarray(self.request["active_modes_zero_based"])
        gamma_source = (
            np.sqrt(self.data["frequencies_cm"] * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
        )
        gamma_base = np.sqrt(self.ev.freq * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
        modal_map = gamma_source[:, None] * self.ev.modes / gamma_base[None, :]
        self.property_base = transform_property_derivatives(
            SonicPropertyDerivatives(*(self.data[k] for k in ("d1", "d2", "d3"))), modal_map
        )
        from matrix_chem import MolecularGeometry
        from matrix_chem.topology.elements import atomic_symbol
        from matrix_chem.symmetry import analyze_molecular_symmetry, cartesian_operation_matrix

        geometry = MolecularGeometry(
            atoms=tuple(atomic_symbol(int(z)) for z in self.data["atomic_numbers"]),
            coordinates_angstrom=self.data["geometry_bohr"] * 0.529177210903,
        )
        symmetry = analyze_molecular_symmetry(
            geometry, distance_tolerance=1e-5, inertia_tolerance=1e-5, max_rotation_order=12
        )
        jacobian = self.data["coordinate_cartesian_jacobian"]
        weights = np.repeat(self.data["masses_amu"], 3)
        gram = jacobian.T @ (weights[:, None] * jacobian)
        property_actions = [None] * len(self.ev.modal_actions)
        for operation in symmetry.operations:
            permutation = np.asarray(operation.permutation) - 1
            if not np.allclose(
                self.data["masses_amu"], self.data["masses_amu"][permutation], rtol=0, atol=1e-12
            ):
                continue
            cartesian = cartesian_operation_matrix(operation.rotation, permutation)
            native = np.linalg.solve(gram, jacobian.T @ (weights[:, None] * (cartesian @ jacobian)))
            modal = np.linalg.solve(self.ev.modes, native @ self.ev.modes)
            errors = [np.max(abs(modal - a)) for a in self.ev.modal_actions]
            index = int(np.argmin(errors))
            if errors[index] < self.ev.field.symmetry_tolerance:
                property_actions[index] = operation.rotation
        if any(a is None for a in property_actions):
            raise ValueError("physical Cartesian actions do not cover the supplied modal group")
        self.property_base, self.property_projection_residuals = project_property_representation(
            self.property_base, self.ev.modal_actions, property_actions
        )
        if max(self.property_projection_residuals) > 1e-5:
            raise ValueError(
                "dipole surface disagrees with physical symmetry beyond acquisition tolerance"
            )
        # Original literature-to-mode assignments already refer to the base high-level frame.
        n = self.ev.n
        unit = {
            label: tuple(int(i == j - 1) for i in range(n))
            for label, j in self.assignments["modes_one_based"].items()
        }
        zero = (0,) * n
        self.sequence_pairs = []
        self.pair_labels = []
        for row in self.assignments["sequences"]:
            a, b = unit[row["carrier"]], unit[row["spectator"]]
            upper = tuple(x + y for x, y in zip(a, b))
            self.sequence_pairs.extend([(a, zero), (upper, b)])
            self.pair_labels.extend([row["carrier"], row["label"]])
        unique = []
        for pair, label in zip(self.sequence_pairs, self.pair_labels):
            if pair not in unique:
                unique.append(pair)
        # Conditional radiative inventory: every listed hot source to the
        # union of measured lower endpoints. This is an explicit input-derived
        # subset, not an assertion of a complete radiative lifetime.
        self.lower_endpoints = sorted({b for a, b in self.sequence_pairs})
        hot_sources = sorted({a for a, b in self.sequence_pairs[1::2]})
        for a in hot_sources:
            for b in self.lower_endpoints:
                if a != b and (a, b) not in unique:
                    unique.append((a, b))
        self.occupation_pairs = unique
        self.pairs = np.asarray(
            [[self.ev.states.index(a), self.ev.states.index(b)] for a, b in unique]
        )
        self.inverse = [unique.index(pair) for pair in self.sequence_pairs]
        h0, _ = self.ev.matrix(self.theta)
        reference, transported, _ = assigned_matrix_result(
            self.ev.states, self.ev.freq * np.exp(self.theta), h0, target_columns=self.targets
        )
        self.reference_columns = assigned_columns(reference)
        for state, column in transported.items():
            self.reference_columns[:, self.ev.states.index(state)] = column

    def context(self, theta):
        theta = np.asarray(theta)
        h, diagnostics = self.ev.matrix(theta)
        freq, f3, f4, g1, g2 = self.ev.modal_tensors(theta)
        result, columns, overlaps = assigned_matrix_result(
            self.ev.states, freq, h, target_columns=self.targets
        )
        result, frame = transport_result_eigenframes(result, self.reference_columns)
        diagnostics["eigenframe_transport"] = frame
        field = self.ev.native_field(theta)
        props = transform_property_derivatives(self.property_base, np.diag(np.exp(-theta / 2)))
        return result, field, props, (freq, self.ev.modes, f3, f4, g1, g2), diagnostics, overlaps

    def evaluate(self, theta, tag, *, limit_pairs=None):
        started = perf_counter()
        result, field, props, modalized, diagnostics, overlaps = self.context(theta)
        workspace = SelectedTransitionWorkspace(
            result, field, props, modalized=modalized, cache_path=self.out / f"{tag}_bare.npz"
        )
        pairs = self.pairs if limit_pairs is None else self.pairs[:limit_pairs]
        orders = workspace.moments(pairs, progress=lambda d: print(tag, json.dumps(d), flush=True))
        values = electric_dipole_rates(result.energies_cm, pairs, orders)
        np.savez_compressed(
            self.out / f"{tag}.npz",
            theta=theta,
            states=np.asarray(result.states),
            pairs=pairs,
            energies_cm=result.energies_cm,
            **values,
        )
        report = dict(
            tag=tag,
            seconds=perf_counter() - started,
            pairs=len(pairs),
            acquired_bare_moments=len(workspace.bare),
            diagnostics=diagnostics,
            minimum_target_overlap=min(overlaps.values()),
            rates_s_inverse=values["rates_s_inverse"].tolist(),
            complete_second_order_property=True,
            property_frame="fixed native surface; recomputed oscillator normalization",
            metric_derivatives_retained=True,
            property_symmetry_projection_relative_residuals=self.property_projection_residuals,
            conditional_lower_endpoint_count=len(self.lower_endpoints),
        )
        (self.out / f"{tag}.json").write_text(json.dumps(report, indent=2, default=_encode) + "\n")
        print(json.dumps(report), flush=True)
        return result, workspace, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--point", default="center")
    parser.add_argument("--limit-pairs", type=int)
    args = parser.parse_args()
    evaluation = ScaledTransitionEvaluation(args.fit_directory, args.output)
    theta = evaluation.theta.copy()
    if args.point != "center":
        sign = 1 if args.point[0] == "p" else -1
        parameter = int(args.point[1:])
        theta[evaluation.active[parameter]] += sign * evaluation.request.get("jacobian_step", 2e-5)
    evaluation.evaluate(theta, args.point, limit_pairs=args.limit_pairs)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
