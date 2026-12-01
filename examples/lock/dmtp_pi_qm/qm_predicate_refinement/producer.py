#!/usr/bin/env python3
"""QM-predicate refinement with a reusable native sector evaluator.

Inputs provide cyclic sectors, assigned level indices and QM surfaces; no
molecular name or experimental value selects an operator or a level. Uses the
existing LOCK trust-region/SVD route and MORPHEUS-style predicate expansion.
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import time

import solve_lock_pi_sectors as _solver
_solver.ROOT = Path(__file__).resolve().parents[4]
from solve_lock_pi_sectors import basis_sector, write
import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import linear_sum_assignment
from matrix_chem import PermutationInversionGridAction
from matrix_rovib import read_lam_rotation_surface
from matrix_rovib.lam_rotation import (
    LAMBasis,
    _apply_lam_hamiltonian,
    _apply_momentum,
    _contracted_lam_operators,
    _assemble_coupled_hamiltonian,
    _rotational_operators,
)
from matrix_rovib.native_rotor import centrifugal_distortion_operators
from matrix_rovib.pi2_rotation import (
    project_covariant_momentum_matrices,
    pi2_rotation_factors,
    assemble_contracted_factors,
)
from matrix_rovib.qm_seeded import (
    _expanded_qm_predicates,
    validate_qm_seed,
    deterministic_blind_split,
)
from matrix_rovib.ram36_fit import fit_ram36_nonlinear


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_kinetic_split(surface, action):
    """Certify that diagonal/cross scaling respects the supplied coordinate action.

    Independent diagonal and cross scales are admissible for signed coordinate
    permutations. Infer that property from the grid action and reject other
    coordinate representations rather than silently breaking their symmetry.
    """
    shape = surface.grid_shape
    d = surface.dimension
    q = np.array(list(itertools.product(*surface.coordinates)))
    steps = np.array([axis[1] - axis[0] for axis in surface.coordinates])
    neighbors = [np.ravel_multi_index(tuple(np.eye(d, dtype=int)[a]), shape) for a in range(d)]
    off = (surface.F_MHz * (1 - np.eye(d))).reshape((-1, d, d))
    for target in action.targets:
        mapped = q[target]
        difference = np.angle(np.exp(1j * (mapped[neighbors] - mapped[0])))
        b = (difference / steps[:, None]).T
        rounded = np.rint(b).astype(int)
        if (
            np.max(abs(b - rounded)) > 1e-8
            or not np.array_equal(abs(rounded).sum(axis=0), np.ones(d))
            or not np.array_equal(abs(rounded).sum(axis=1), np.ones(d))
        ):
            raise ValueError("independent F cross scale requires signed coordinate permutations")
        predicted = (q - q[0]) @ rounded.T + mapped[0]
        if np.max(abs(np.exp(1j * (mapped - predicted)) - 1)) > 1e-8:
            raise ValueError("PI grid action is not the inferred affine coordinate map")
        if np.max(abs(off[target] - rounded @ off @ rounded.T)) > 1e-9 * max(1.0, np.max(abs(off))):
            raise ValueError("off-diagonal kinetic field is not PI covariant")


def invariant_potential_fields(surface, action, limit, template=None):
    """Choose a full-rank invariant scalar span within the measured bandwidth."""
    from itertools import product

    q = np.array(list(product(*surface.coordinates)))
    modes = np.array(
        [
            k
            for k in product(range(-limit, limit + 1), repeat=surface.dimension)
            if any(k) and next(v for v in k if v) > 0
        ]
    )
    phase = q @ modes.T
    raw = np.column_stack((np.cos(phase), np.sin(phase)))
    projected = np.mean(raw[action.targets], axis=0)
    projected -= projected.mean(axis=0)
    _, r, piv = qr(projected, mode="economic", pivoting=True)
    rank = int(np.sum(abs(np.diag(r)) > abs(r[0, 0]) * 1e-9))
    if template is not None:
        if template["bandwidth_limit"] != limit or template["modes"] != modes.tolist():
            raise ValueError("invariant potential basis differs from the saved fit model")
        piv = np.array(template["selected_dictionary_columns"], dtype=int)
        if len(piv) != rank:
            raise ValueError("invariant potential rank differs from the saved fit model")
    fields = projected[:, piv[:rank]]
    norm = np.sqrt(np.mean(fields**2, axis=0))
    fields /= norm
    target = surface.potential_MHz.ravel() - np.mean(surface.potential_MHz)
    coeff = np.linalg.lstsq(fields, target, rcond=None)[0]
    remainder = surface.potential_MHz.ravel() - fields @ coeff
    if np.ptp(remainder) > 1e-4:
        raise ValueError("potential contains components outside the identifiable Fourier span")
    return (
        fields * coeff,
        remainder,
        {
            "bandwidth_limit": limit,
            "independent_nonconstant_fields": rank,
            "selected_dictionary_columns": piv[:rank].tolist(),
            "modes": modes.tolist(),
            "coefficients_MHz": coeff.tolist(),
            "maximum_remainder_variation_MHz": float(np.ptp(remainder)),
        },
    )


class Evaluator:
    def __init__(self, args, seed=None):
        self.args = args
        self.out = args.output
        self.out.mkdir(parents=True, exist_ok=True)
        self.source_surface = read_lam_rotation_surface(args.surface)
        surface = self.source_surface
        ref = surface.R_MHz.reshape((-1, 3, 3))[np.argmin(surface.potential_MHz)]
        abc, axes = np.linalg.eigh(ref)
        abc = abc[::-1]
        axes = axes[:, ::-1]
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        action = PermutationInversionGridAction.from_dict(surface.metadata["oracle_pi_grid_action"])
        rotations = np.broadcast_to(axes, (action.targets.shape[1], 3, 3))
        action = action.reframe(rotations)
        # Separate principal-component scales require invariant axis projectors.
        for a in range(3):
            projector = np.eye(3)[a : a + 1].T @ np.eye(3)[a : a + 1]
            c = action.compensating_rotations
            if np.max(abs(c.swapaxes(-1, -2) @ projector @ c - projector)) > 1e-8:
                raise ValueError("principal-axis scaling is not invariant for this PI group")
        surface = replace(
            surface,
            R_MHz=np.einsum("ba,...bc,cd->...ad", axes, surface.R_MHz, axes),
            rho=np.einsum("ba,...bm->...am", axes, surface.rho),
            metadata={**surface.metadata, "oracle_pi_grid_action": action.to_dict()},
        )
        self.surface = surface
        self.abc = abc
        basis_template = None
        basis_model = args.basis_model
        if basis_model is None and args.evaluate is not None:
            basis_model = args.evaluate.parent / "model.json"
        if basis_model is not None:
            basis_template = json.loads(basis_model.read_text())["potential"]
        self.potential_fields, self.remainder, self.potential_info = invariant_potential_fields(
            surface, action, args.bandwidth, basis_template
        )
        quartet = json.loads(args.quartic.read_text())
        self.quartic = np.array(quartet["native_signed_coefficients_MHz"])
        self.reduction = quartet["reduction"]
        comparison = json.loads(args.comparison.read_text())
        if comparison["assignment_uses_observed_frequencies"]:
            raise ValueError("frequency-selected assignments are not admissible")
        import csv

        with args.lines.open() as f:
            rows = list(csv.DictReader(f))
        self.rows = [row for row in rows if row["included_in_published_fit"] == "true"]
        self.observed = np.array([float(row["observed_GHz"]) * 1000 for row in self.rows])
        # The publication supplies a common resolution, not individual standard
        # errors. Equal 2 kHz fit weights are explicit, not invented error bars.
        self.sigma = np.full(len(self.rows), args.line_scale_MHz)
        labels = [
            ",".join(
                row[k]
                for k in ("upper_J", "upper_Ka", "upper_Kc", "lower_J", "lower_Ka", "lower_Kc")
            )
            for row in self.rows
        ]
        self.training = np.array(
            [
                r["role"] == "training"
                for r in deterministic_blind_split(
                    [{"label": label} for label in labels],
                    validation_fraction=args.validation_fraction,
                )
            ]
        )
        self.mapping = comparison["published_to_native_sector"]
        spectrum = json.loads(args.spectrum.read_text())
        self.orders = spectrum["translation_orders"]
        keys = list(spectrum["runs"])
        nmax = max(int(k.split("_")[0][4:]) for k in keys)
        cmax = max(int(k.split("_")[2][6:]) for k in keys)
        self.selectors = {}
        for row in self.rows:
            sector = self.mapping[row["torsional_species"]]
            levels = spectrum["runs"][f"grid{nmax}_sigma{sector}_states{cmax}"]["levels"]
            table = {(v["J"], v["Ka"], v["Kc"]): v["native_eigenindex"] for v in levels}
            for side in ("upper", "lower"):
                key = tuple(int(row[side + "_" + k]) for k in ("J", "Ka", "Kc"))
                self.selectors[sector, *key] = table[key]
        self.block_keys = sorted({(k[0], k[1]) for k in self.selectors})
        self.sectors = {}
        self.parameters = []

        def parameter(name, sigma, bounds, source):
            self.parameters.append(
                {
                    "name": name,
                    "path": name,
                    "value": 1.0,
                    "sigma": sigma,
                    "scale": sigma,
                    "lower": bounds[0],
                    "upper": bounds[1],
                    "use_as_prior": False,
                }
            )
            return {
                "name": name,
                "path_pattern": name,
                "sigma": sigma * args.predicate_width_factor,
                "source": source,
            }

        predicates = []
        for a in range(3):
            predicates.append(
                parameter(
                    f"R.{a}.scale",
                    0.03,
                    (0.8, 1.2),
                    "B3LYP QM rotational metric; 3% modeling width",
                )
            )
        predicates.append(
            parameter("F.scale", 0.05, (0.5, 1.5), "B3LYP QM internal metric; 5% modeling width")
        )
        for a in range(3):
            predicates.append(
                parameter(
                    f"rho.{a}.scale",
                    0.10,
                    (0.5, 1.5),
                    "B3LYP QM rotation-LAM coupling; 10% modeling width",
                )
            )
        for k in range(self.potential_fields.shape[1]):
            predicates.append(
                parameter(
                    f"potential.{k}.scale",
                    0.20,
                    (-5, 5),
                    "identifiable invariant QM Fourier field; 20% modeling width; no V6 prior",
                )
            )
        for k in range(5):
            predicates.append(
                parameter(
                    f"quartic.{k}.scale",
                    1.0,
                    (-100, 100),
                    "MP2 primary Table S6(a) calculated quartic; 100% modeling width",
                )
            )
        if args.independent_F_cross:
            if surface.dimension < 2:
                raise ValueError("independent kinetic cross terms require at least two LAMs")
            validate_kinetic_split(surface, action)
            predicates.append(
                parameter(
                    "F.off_diagonal.scale",
                    0.5,
                    (-10, 10),
                    "QM off-diagonal kinetic metric; 50% declared modeling width",
                )
            )
            diagonal = surface.F_MHz * np.eye(surface.dimension)
            off = surface.F_MHz - diagonal
            for f_value, c_value in itertools.product((0.5, 1.5), (-10, 10)):
                if np.min(np.linalg.eigvalsh(f_value * diagonal + c_value * off)) <= 0:
                    raise ValueError("declared F bounds do not preserve kinetic positivity")
        self.seed = {
            "schema": "matrix.lock.qm_seed.v1",
            "method": "QM tensor/Fourier model plus MP2 quartic constants",
            "parameters": self.parameters,
            "predicates": predicates,
            "uncertainty_policy": "These relative predicate widths are declared model-discrepancy assumptions, not calibrated ab initio uncertainties; fitted measurement values do not set their centers or widths.",
        }
        validate_qm_seed(self.seed)
        # Fixed numerical scales set optimizer coordinates, without fit priors.
        self.dpi2_reference_MHz = np.full(3, 0.01)
        self.dpi2_names = ("Dpi2.J.scale", "Dpi2.K.scale", "Dpi2.minus.scale")
        if args.pi2_rotation:
            self.parameters = list(self.parameters)
            for name in self.dpi2_names:
                self.parameters.append({"name": name, "path": name, "value": 0.0,
                                        "sigma": 1.0e6, "scale": 1.0, "lower": -100.0,
                                        "upper": 100.0, "use_as_prior": False})
        self.expanded = _expanded_qm_predicates(self.seed, require_fitted_match=True)
        self.names = [p["path"] for p in self.parameters]
        self.parameter_index = {name: i for i, name in enumerate(self.names)}
        if seed is not None:
            self.seed = seed
        contraction_surface = surface
        if args.recontract is not None:
            at = json.loads(args.recontract.read_text())["parameters"]
            potential = self.remainder + sum(
                at[f"potential.{k}.scale"] * v for k, v in enumerate(self.potential_fields.T)
            )
            contraction_surface = replace(
                surface,
                potential_MHz=potential.reshape(surface.grid_shape),
                F_MHz=surface.F_MHz * at["F.scale"]
                + (at.get("F.off_diagonal.scale", at["F.scale"]) - at["F.scale"])
                * surface.F_MHz
                * (1 - np.eye(surface.dimension)),
                geometric_potential_MHz=surface.geometric_potential_MHz * at["F.scale"],
            )
        for name in sorted(set(k[0] for k in self.block_keys)):
            sigma = tuple(map(int, name))
            (self.out / "basis").mkdir(exist_ok=True)
            arrays, info = basis_sector(
                contraction_surface, sigma, self.orders, args.states, self.out / "basis"
            )
            u = arrays["vectors"]
            project = lambda values: u.conj().T @ (np.asarray(values)[:, None] * u)
            potentials = np.array([project(v) for v in self.potential_fields.T])
            rem = project(self.remainder)
            if args.recontract is None:
                h0 = np.diag(arrays["energies"])
                linear = arrays["linear"]
            else:
                h0 = u.conj().T @ _apply_lam_hamiltonian(
                    surface,
                    u,
                    potential=(surface.potential_MHz + surface.geometric_potential_MHz).ravel(),
                )
                linear = _contracted_lam_operators(
                    surface, LAMBasis(arrays["energies"], u, (), None, "scipy-sector")
                )["linear"]
            kinetic = h0 - potentials.sum(axis=0) - rem
            f = surface.F_MHz.reshape((-1, surface.dimension, surface.dimension))
            rho = surface.rho.reshape((-1, 3, surface.dimension))
            rr = surface.R_MHz.reshape((-1, 3, 3))
            Q = np.array(
                [
                    [project(np.einsum("qm,qmn,qn->q", rho[:, a], f, rho[:, b])) for b in range(3)]
                    for a in range(3)
                ]
            )
            R = np.array([[project(rr[:, a, b]) for b in range(3)] for a in range(3)])
            cross_K = np.zeros_like(kinetic)
            cross_L = np.zeros_like(linear)
            cross_Q = np.zeros_like(Q)
            if args.independent_F_cross:
                pu = [_apply_momentum(surface, mu, u) for mu in range(surface.dimension)]
                for mu in range(surface.dimension):
                    for nu in range(surface.dimension):
                        if mu == nu:
                            continue
                        cross_K += pu[mu].conj().T @ (f[:, mu, nu, None] * pu[nu])
                        for a in range(3):
                            cross_L[a] -= u.conj().T @ (
                                _apply_momentum(
                                    surface, mu, (f[:, mu, nu] * rho[:, a, nu])[:, None] * u
                                )
                                + (f[:, mu, nu] * rho[:, a, mu])[:, None] * pu[nu]
                            )
                            for b in range(3):
                                cross_Q[a, b] += project(
                                    rho[:, a, mu] * f[:, mu, nu] * rho[:, b, nu]
                                )
            higher_order = {}
            if args.pi2_rotation:
                p2, prho, rho2 = project_covariant_momentum_matrices(
                    u,
                    surface.rho.reshape((-1, 3, surface.dimension)),
                    lambda mu, values: _apply_momentum(surface, mu, values),
                )
                higher_order = {"p2": p2, "prho": prho, "rho2": rho2}
            self.sectors[name] = {
                "U": u,
                **higher_order,
                "K": kinetic,
                "V": potentials,
                "constant": rem,
                "L": linear,
                "Q": Q,
                "R": R,
                "basis_info": info,
                "cross_K": cross_K,
                "cross_L": cross_L,
                "cross_Q": cross_Q,
            }
        self.workers = args.workers
        self.accepted_vectors = {}
        self.last = None
        self.calls = 0
        self.seconds = 0.0
        self.rotations = {J: _rotational_operators(J, "Ir") for _, J in self.block_keys}
        self.quartic_ops = {
            J: centrifugal_distortion_operators(J, self.reduction, "Ir")[:5]
            for _, J in self.block_keys
        }
        write(self.out / "qm_seed.json", self.seed)
        write(
            self.out / "model.json",
            {
                "parameter_names": self.names,
                "pi2_rotation": args.pi2_rotation,
                "pi2_operator_definition": "{sum_mu (p_mu-rho_mu.J)^2, B}; B=J^2, Ja^2, Jb^2-Jc^2" if args.pi2_rotation else None,
                "pi2_parameter_scale_MHz": self.dpi2_reference_MHz.tolist() if args.pi2_rotation else None,
                "contraction_reference": None
                if args.recontract is None
                else {"path": str(args.recontract), "sha256": sha(args.recontract)},
                "potential": self.potential_info,
                "principal_rotation": axes.tolist(),
                "reference_ABC_MHz": abc.tolist(),
                "training_count": int(self.training.sum()),
                "validation_count": int((~self.training).sum()),
                "split_unit": "all torsional components of a rotational transition share a role",
                "line_scale_MHz": args.line_scale_MHz,
                "line_scale_status": "equal weighting scale, not individual published uncertainties",
                "input_sha256": {
                    key: sha(getattr(args, key))
                    for key in ("surface", "quartic", "comparison", "lines", "spectrum")
                },
                "geometric_potential_policy": "QM U_w retained as part of the internal kinetic operator and scales with F; fitted constants are effective Hamiltonian corrections, not a refitted Cartesian geometry",
            },
        )

    def block(self, key, x, derivatives, cached=None):
        name, J = key
        s = self.sectors[name]
        n = len(s["K"])
        nr = 2 * J + 1
        rot = self.rotations[J]
        npot = len(s["V"])
        rs = x[:3]
        f = x[3]
        r = x[4:7]
        pv = x[7 : 7 + npot]
        d = x[7 + npot : 12 + npot]
        cross_index = self.parameter_index.get("F.off_diagonal.scale", len(x) - 1)
        cross_delta = x[cross_index] - f if self.args.independent_F_cross else 0.0
        dpi2_scales = (np.array([x[self.parameter_index[n]] for n in self.dpi2_names])
                       if self.args.pi2_rotation else np.zeros(3))
        if cached is None:
            lam = (
                f * s["K"]
                + cross_delta * s["cross_K"]
                + np.einsum("p,pij->ij", pv, s["V"])
                + s["constant"]
            )
            linear = r[:, None, None] * (f * s["L"] + cross_delta * s["cross_L"])
            quadratic = s["R"] + r[:, None, None, None] * r[None, :, None, None] * (
                f * s["Q"] + cross_delta * s["cross_Q"]
            )
            distortion = sum(
                self.quartic[k] * d[k] * op for k, op in enumerate(self.quartic_ops[J])
            )
            distortion += sum((rs[a] - 1) * self.abc[a] * (rot[a] @ rot[a]) for a in range(3))
            h, backend = _assemble_coupled_hamiltonian(
                np.zeros(n), linear, quadratic, rot, distortion, backend="compiled"
            )
            if self.args.pi2_rotation and np.any(dpi2_scales):
                dpi2_ops, _ = pi2_rotation_factors(s["p2"], s["prho"], s["rho2"], rot, r)
                for k in range(3):
                    h += (self.dpi2_reference_MHz[k] * dpi2_scales[k]) * assemble_contracted_factors(n, nr, dpi2_ops[k])
            hh = h.reshape(n, nr, n, nr)
            for k in range(nr):
                hh[:, k, :, k] += lam
            energy, v = eigh(h, subset_by_index=(0, nr - 1), driver="evr")
            anchor = self.accepted_vectors.get(key)
            overlap_min = 1.0
            if anchor is not None:
                weights = abs(anchor.conj().T @ v) ** 2
                rows, cols = linear_sum_assignment(-weights)
                energy = energy[cols]
                v = v[:, cols]
                overlap_min = float(np.min(weights[rows, cols]))
                if overlap_min < 0.7:
                    raise ValueError(
                        f"fit step loses state correlation: {key} overlap {overlap_min}"
                    )
        else:
            _, energy, _, v, overlap_min, backend = cached
        grad = None
        if derivatives:
            wave = v.reshape(n, nr, nr)

            def expect(a, b=None):
                av = (a @ wave.reshape(n, -1)).reshape(n, nr, nr)
                if b is not None:
                    av = np.einsum("kl,jls->jks", b, av, optimize=True)
                return np.einsum("iks,iks->s", wave.conj(), av, optimize=True).real

            eye = np.eye(n)
            lf = np.array([expect(s["L"][a], rot[a]) for a in range(3)])
            qf = np.array(
                [[expect(s["Q"][a, b], rot[a] @ rot[b]) for b in range(3)] for a in range(3)]
            )
            columns = [self.abc[a] * expect(eye, rot[a] @ rot[a]) for a in range(3)]
            columns.append(expect(s["K"]) + r @ lf + np.einsum("a,b,abs->s", r, r, qf))
            columns.extend(
                f * (lf[a] + sum(r[b] * (qf[a, b] + qf[b, a]) for b in range(3))) for a in range(3)
            )
            cross_gradient = None
            if self.args.independent_F_cross:
                lc = np.array([expect(s["cross_L"][a], rot[a]) for a in range(3)])
                qc = np.array(
                    [
                        [expect(s["cross_Q"][a, b], rot[a] @ rot[b]) for b in range(3)]
                        for a in range(3)
                    ]
                )
                cross_gradient = expect(s["cross_K"]) + r @ lc + np.einsum("a,b,abs->s", r, r, qc)
                columns[3] -= cross_gradient
                for a in range(3):
                    columns[4 + a] += cross_delta * (
                        lc[a] + sum(r[b] * (qc[a, b] + qc[b, a]) for b in range(3))
                    )
            columns.extend(expect(field) for field in s["V"])
            columns.extend(
                self.quartic[k] * expect(eye, op) for k, op in enumerate(self.quartic_ops[J])
            )
            if cross_gradient is not None:
                columns.append(cross_gradient)
            if self.args.pi2_rotation:
                dpi2_ops, dpi2_rho_derivatives = pi2_rotation_factors(
                    s["p2"], s["prho"], s["rho2"], rot, r
                )
                diagonal = lambda operator: np.sum(v.conj() * (operator @ v), axis=0).real
                for k in range(3):
                    base = self.dpi2_reference_MHz[k]
                    columns.append(base * diagonal(assemble_contracted_factors(n, nr, dpi2_ops[k])))
                for a in range(3):
                    total = np.zeros(len(energy))
                    for k in range(3):
                        if dpi2_scales[k] != 0.0:
                            op = assemble_contracted_factors(n, nr, dpi2_rho_derivatives[a][k])
                            total += self.dpi2_reference_MHz[k] * dpi2_scales[k] * diagonal(op)
                    columns[4 + a] += total
            grad = np.array(columns).T
        return key, energy, grad, v, overlap_min, backend

    def __call__(self, values, derivatives):
        x = np.array([values[name] for name in self.names])
        started = time.perf_counter()
        if (
            self.last is not None
            and np.array_equal(x, self.last[0])
            and (not derivatives or self.last[2] is not None)
        ):
            return self.last[1], self.last[2]
        cached = self.last[4] if self.last is not None and np.array_equal(x, self.last[0]) else {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            blocks = list(
                pool.map(
                    lambda key: self.block(key, x, derivatives, cached.get(key)), self.block_keys
                )
            )
        levels = {key: (energy, grad) for key, energy, grad, *_ in blocks}
        predicted = []
        jac = []
        for row in self.rows:
            name = self.mapping[row["torsional_species"]]
            parts = []
            cols = []
            for side in ("upper", "lower"):
                J, ka, kc = (int(row[side + "_" + k]) for k in ("J", "Ka", "Kc"))
                index = self.selectors[name, J, ka, kc]
                energy, gradient = levels[name, J]
                parts.append(energy[index])
                if derivatives:
                    cols.append(gradient[index])
            predicted.append(parts[0] - parts[1])
            if derivatives:
                jac.append(cols[0] - cols[1])
        predicted = np.array(predicted)
        jac = np.array(jac) if derivatives else None
        self.last = (
            x,
            predicted,
            jac,
            {key: v for key, _, _, v, *_ in blocks},
            {block[0]: block for block in blocks},
        )
        self.calls += 1
        self.seconds += time.perf_counter() - started
        print(
            json.dumps(
                {
                    "evaluation": self.calls,
                    "derivatives": derivatives,
                    "seconds": time.perf_counter() - started,
                    "training_rms_MHz": float(
                        np.sqrt(
                            np.mean((predicted[self.training] - self.observed[self.training]) ** 2)
                        )
                    ),
                    "minimum_state_overlap": min(b[-2] for b in blocks),
                }
            ),
            flush=True,
        )
        return predicted, jac

    def accept(self, values):
        self(values, False)
        self.accepted_vectors = self.last[3]


def diagnostics(jac, scales, sigma, training):
    a = jac[training] * scales[None, :] / sigma[training, None]
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return {
        "singular_values": s.tolist(),
        "rank_at_relative_1e-10": int(np.sum(s > s[0] * 1e-10)),
        "condition_number": float(s[0] / s[-1]),
        "weakest_scaled_direction": vt[-1].tolist(),
    }


def fit_trf(model, initial, scales, bounds, predicates, args):
    """Use the SVD trust-region least-squares route already used by LOCK LAM fits.

    Solving the damped subproblem avoids radial clipping of an ill-conditioned
    unconstrained Gauss-Newton direction. Accepted Jacobian calls checkpoint
    parameters and state anchors; rejected trial points cannot change anchors.
    """
    from scipy.optimize import least_squares
    from matrix_rovib.ram36_fit import _atomic_json

    names = model.names
    width = np.array([predicates.get(n, (0.0, 1.0e6))[1] for n in names])
    center = np.array([predicates.get(n, (0.0, 1.0e6))[0] for n in names])
    scale = np.array([scales[n] for n in names])
    initial_array = np.array([initial[n] for n in names])
    start = initial_array.copy()
    history = []
    checkpoint = args.output / "trf_checkpoint.json"
    fingerprint = sha(args.output / "model.json") + sha(args.output / "qm_seed.json")
    if args.resume:
        saved = json.loads(checkpoint.read_text())
        if saved["input_fingerprint"] != fingerprint:
            raise ValueError("TRF resume inputs changed")
        start = np.array([saved["parameters"][n] for n in names])
        history = saved["history"]
    elif args.start_fit:
        saved = json.loads(args.start_fit.read_text())
        start = np.array(
            [
                saved["parameters"].get(
                    n,
                    saved["parameters"].get("F.scale", initial[n])
                    if n == "F.off_diagonal.scale"
                    else initial[n],
                )
                for n in names
            ]
        )
    pack = lambda x: dict(zip(names, map(float, x), strict=True))
    # Restore the physical last point before continuing; do not restart the fit.
    model(pack(start), True)
    model.accept(pack(start))

    def residual(x):
        prediction, _ = model(pack(x), False)
        return np.r_[
            (prediction[model.training] - model.observed[model.training])
            / model.sigma[model.training],
            (x - center) / width,
        ]

    def jacobian(x):
        prediction, jac = model(pack(x), True)
        model.accept(pack(x))
        row = {
            "parameters": pack(x),
            "training_rms_MHz": float(
                np.sqrt(np.mean((prediction[model.training] - model.observed[model.training]) ** 2))
            ),
            "prior_chi_square": float(np.sum(((x - center) / width) ** 2)),
        }
        history.append(row)
        _atomic_json(
            checkpoint,
            {"parameters": pack(x), "history": history, "input_fingerprint": fingerprint},
        )
        return np.vstack(
            (jac[model.training] / model.sigma[model.training, None], np.diag(1 / width))
        )

    result = least_squares(
        residual,
        start,
        jac=jacobian,
        method="trf",
        tr_solver="exact",
        x_scale=scale,
        bounds=([bounds[n][0] for n in names], [bounds[n][1] for n in names]),
        max_nfev=args.iterations,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-7,
    )
    prediction, jac = model(pack(result.x), True)
    weighted = jac[model.training] * scale / model.sigma[model.training, None]
    augmented = np.vstack((weighted, np.diag(scale / width)))
    _, s, vt = np.linalg.svd(augmented, full_matrices=False)
    covariance = (scale[:, None] * vt.T) @ np.diag(1 / s**2) @ (vt * scale[None, :])
    data_s = np.linalg.svd(weighted, compute_uv=False)
    errors = prediction - model.observed
    return {
        "schema": "matrix.lock.pi_qm_predicate_fit.v1",
        "parameters": pack(result.x),
        "parameter_names": names,
        "rank": int(np.sum(s > s[0] * 1e-10)),
        "data_only_rank": int(np.sum(data_s > data_s[0] * 1e-10)),
        "covariance": covariance.tolist(),
        "standard_errors": dict(zip(names, np.sqrt(np.diag(covariance)).tolist(), strict=True)),
        "covariance_scope": "formal SVD covariance conditional on declared equal line weights and assumed QM predicate widths; no model-discrepancy correction",
        "training_rms_MHz": float(np.sqrt(np.mean(errors[model.training] ** 2))),
        "validation_rms_MHz": float(np.sqrt(np.mean(errors[~model.training] ** 2)))
        if np.any(~model.training)
        else None,
        "prior_chi_square": float(np.sum(((result.x - center) / width) ** 2)),
        "predicate_pulls": dict(zip(names, ((result.x - center) / width).tolist(), strict=True)),
        "history": history,
        "predictions_MHz": prediction.tolist(),
        "residuals_MHz": errors.tolist(),
        "optimizer": {
            "method": "scipy.optimize.least_squares/trf/exact",
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": result.nfev,
            "njev": result.njev,
            "optimality": float(result.optimality),
        },
        "resumed_from": str(args.start_fit)
        if args.start_fit
        else (str(checkpoint) if args.resume else None),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("surface", "quartic", "comparison", "lines", "spectrum", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--states", type=int, default=49)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bandwidth", type=int, default=4)
    p.add_argument("--line-scale-MHz", type=float, default=0.002)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--predicate-width-factor", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=25)
    p.add_argument("--solver", choices=("trf", "ram36"), default="trf")
    p.add_argument("--start-fit", type=Path)
    p.add_argument("--basis-model", type=Path)
    p.add_argument("--recontract", type=Path)
    p.add_argument("--independent-F-cross", action="store_true")
    p.add_argument("--pi2-rotation", action="store_true",
                   help="fit the three general anticommutators of covariant LAM momentum squared with rotation")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--evaluate", type=Path)
    p.add_argument("--diagnostic-only", action="store_true")
    args = p.parse_args()
    model = Evaluator(args)
    initial = {p["path"]: p["value"] for p in model.parameters}
    scales = {p["path"]: p["scale"] for p in model.parameters}
    bounds = {p["path"]: (p["lower"], p["upper"]) for p in model.parameters}
    predicates = {p["path"]: (p["value"], p["sigma"]) for p in model.expanded}
    if args.evaluate:
        values = json.loads(args.evaluate.read_text())["parameters"]
        prediction, jac = model(values, True)
        model.accept(values)
        direction = np.array([(-1.0) ** i * scales[n] for i, n in enumerate(model.names)])
        h = 1e-3
        yp, _ = model({n: values[n] + h * direction[i] for i, n in enumerate(model.names)}, False)
        ym, _ = model({n: values[n] - h * direction[i] for i, n in enumerate(model.names)}, False)
        fd = (yp - ym) / (2 * h)
        analytic = jac @ direction
        relative = float(np.linalg.norm(fd - analytic) / np.linalg.norm(analytic))
        if relative > 1e-5:
            raise ValueError("fitted-point analytic Jacobian directional check failed")
        write(
            args.output / "evaluation.json",
            {
                "parameters": values,
                "predictions_MHz": prediction.tolist(),
                "rms_MHz": float(np.sqrt(np.mean((prediction - model.observed) ** 2))),
                "jacobian": jac.tolist(),
                "jacobian_directional_relative_error": relative,
                "jacobian_directional_maximum_MHz": float(np.max(abs(fd - analytic))),
                "seconds": model.seconds,
                "producer_sha256": sha(Path(__file__)),
            },
        )
        return
    prediction, jac = model(initial, True)
    model.accept(initial)
    audit = diagnostics(jac, np.array(list(scales.values())), model.sigma, model.training)
    # Directional finite differences independently verify the analytic callback.
    direction = np.array([(-1.0) ** i * scales[n] for i, n in enumerate(model.names)])
    h = 1e-3
    plus = {n: initial[n] + h * direction[i] for i, n in enumerate(model.names)}
    minus = {n: initial[n] - h * direction[i] for i, n in enumerate(model.names)}
    yp, _ = model(plus, False)
    ym, _ = model(minus, False)
    fd = (yp - ym) / (2 * h)
    analytic = jac @ direction
    audit["jacobian_directional_relative_error"] = float(
        np.linalg.norm(fd - analytic) / np.linalg.norm(analytic)
    )
    audit["jacobian_directional_maximum_MHz"] = float(np.max(abs(fd - analytic)))
    write(args.output / "initial_identifiability.json", audit)
    if audit["jacobian_directional_relative_error"] > 1e-5:
        raise ValueError("analytic Jacobian directional check failed")
    if args.diagnostic_only:
        return
    if args.solver == "trf":
        fit = fit_trf(model, initial, scales, bounds, predicates, args)
    else:
        fit = fit_ram36_nonlinear(
            initial,
            model.observed,
            model.sigma,
            model,
            parameter_scales=scales,
            parameter_bounds=bounds,
            parameter_priors=predicates,
            training_mask=model.training,
            maximum_iterations=args.iterations,
            jacobian_refresh_interval=1,
            checkpoint=args.output / "checkpoint.json",
            resume=args.resume,
            accepted_callback=model.accept,
        )
    prediction, jac = model(fit["parameters"], True)
    fit["final_exact_jacobian_diagnostics"] = diagnostics(
        jac, np.array(list(scales.values())), model.sigma, model.training
    )
    fit["predictor_calls"] = model.calls
    fit["predictor_seconds"] = model.seconds
    fit["model_scope"] = (
        "Shared physical tensors and identifiable invariant Fourier fields, QM-seeded Watson quartics, and optional generic covariant-momentum rotation anticommutators; no line-specific corrections"
    )
    fit["predicate_widths_calibrated"] = False
    fit["producer_sha256"] = sha(Path(__file__))
    fit["bound_contacts"] = [
        n for n in model.names if any(abs(fit["parameters"][n] - b) < 1e-7 for b in bounds[n])
    ]
    write(args.output / "fit.json", fit)
    print(
        json.dumps(
            {
                "fit_rms_MHz": fit["training_rms_MHz"],
                "validation_rms_MHz": fit["validation_rms_MHz"],
                "rank": fit["data_only_rank"],
                "seconds": model.seconds,
                "bound_contacts": fit["bound_contacts"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
