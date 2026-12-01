"""Native ESALC geometry binding for LOCK joint assigned-spectrum fits."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import qr
from scipy.optimize import least_squares

from matrix_smith import build_eckart_constrained_gic_chart, evaluate_gic_values

from .contracts import QMParameterPredicate
from .fit_outputs import _geometry_parameters
from .measurement_model import _predicate_observations, _predicate_values


class SharedGeometrySpectralParameterization:
    """Bind isotope rotational tensors to one native SMITH geometry.

    The supplied ``rotational_tensor_model(system, geometry, masses)`` returns
    the effective symmetric tensor in the frozen chart body frame, in MHz.
    It owns the physical LAM/vibrational approximation and its provenance;
    this binding introduces no independent effective rotational constants.
    Spin and centrifugal parameters remain under LOCK's ordinary controls.
    Coordinates are displacements in the supplied native full-rank ESALC
    definition, with Eckart constraints, never a replacement internal basis.
    With ``hard_predicates=True``, a rank-revealing partition eliminates
    dependent native coordinate values by solving the predicate equations.
    The remaining fit variables are native ESALC coordinates, not rotated
    null-space coordinates. Redundant compatible predicates are supported.
    ``exact_predicates`` can coexist with ordinary soft ``predicates``.
    ``bounded_predicates`` impose center +/- sigma inequality limits, with
    sigma interpreted as a half-width rather than a statistical error. LOCK
    handles these through its general constrained optimizer.

    """

    def __init__(
        self, definition, reference_angstrom, atoms: Sequence[str],
        chart_masses_amu, isotope_masses_amu: Mapping[str, Sequence[float]],
        active_coordinate_indices: Sequence[int],
        rotational_tensor_model: Callable,
        *, predicates: Sequence[QMParameterPredicate] = (),
        hard_predicates: bool = False,
        exact_predicates: Sequence[QMParameterPredicate] = (),
        bounded_predicates: Sequence[QMParameterPredicate] = (),
        provenance: Mapping | None = None,
    ):
        self.definition = definition
        self.reference = np.asarray(reference_angstrom, float).copy()
        self.atoms = tuple(atoms)
        self.masses = {key: np.asarray(value, float).copy() for key, value in isotope_masses_amu.items()}
        self.indices = tuple(int(i) for i in active_coordinate_indices)
        if (not self.masses or len(self.atoms) != len(self.reference)
                or not self.indices or len(set(self.indices)) != len(self.indices)
                or any(i < 0 or i >= definition.rank for i in self.indices)):
            raise ValueError("invalid shared-geometry systems or active native coordinates")
        if any(m.shape != (len(self.reference),) or np.any(m <= 0)
               or not np.all(np.isfinite(m)) for m in self.masses.values()):
            raise ValueError("isotope masses must be finite, positive and match the geometry")
        self.chart = build_eckart_constrained_gic_chart(
            definition, self.reference, np.asarray(chart_masses_amu, float),
            max_iterations=60,
        )
        self.labels = tuple(gic.name for gic in definition.gics)
        self.controlled_targets = tuple(
            (system, f"rotor.{axis}_MHz") for system in self.masses for axis in "ABC"
        )
        self.model = rotational_tensor_model
        self.predicates = tuple(predicates)
        self.centers, self.weights, self.predicate_labels = _predicate_observations(self.predicates, self.labels)
        self.hard_predicates = bool(hard_predicates)
        if self.hard_predicates and not self.predicates:
            raise ValueError("hard predicate elimination requires predicates")
        self.exact_predicates = tuple(exact_predicates) + (self.predicates if self.hard_predicates else ())
        self.exact_centers, self.exact_weights, _ = _predicate_observations(self.exact_predicates, self.labels)
        self.bounded_predicates = tuple(bounded_predicates)
        self.bound_centers, self.bound_weights, _ = _predicate_observations(self.bounded_predicates, self.labels)
        self.dependent_indices = ()
        if self.exact_predicates:
            origin = np.zeros(self.definition.rank)
            columns = []
            for index in self.indices:
                plus, minus = origin.copy(), origin.copy()
                plus[index], minus[index] = 1e-6, -1e-6
                columns.append((self._displacement_residual(plus) - self._displacement_residual(minus)) / 2e-6)
            jacobian = np.column_stack(columns)
            _, _, pivots = qr(jacobian, mode="economic", pivoting=True)
            singular = np.linalg.svd(jacobian, compute_uv=False)
            rank = int(np.count_nonzero(singular > singular[0] * 1e-8)) if len(singular) else 0
            if rank == 0:
                raise ValueError("hard predicates have zero rank in the active native coordinates")
            self.dependent_indices = tuple(self.indices[i] for i in pivots[:rank])
            self.indices = tuple(i for i in self.indices if i not in self.dependent_indices)
        self.parameter_names = tuple(f"geometry:{self.labels[i]}" for i in self.indices)
        self.provenance = dict(provenance or {})
        self._geometry_cache = {}

    def _displacement_residual(self, displacement):
        geometry = self.chart.geometry_at_displacement_angstrom(displacement)
        q = evaluate_gic_values(self.definition, coordinates_angstrom=geometry)
        predicted = _predicate_values(self.exact_predicates, self.labels, q, geometry)
        return (predicted - self.exact_centers) * np.sqrt(self.exact_weights)

    def geometry(self, values):
        key = np.asarray([values[name] for name in self.parameter_names], dtype=float).tobytes()
        if key in self._geometry_cache:
            return self._geometry_cache[key].copy()
        displacement = np.zeros(self.definition.rank)
        displacement[list(self.indices)] = [values[name] for name in self.parameter_names]
        if self.exact_predicates:
            def constraint(dependent):
                displacement[list(self.dependent_indices)] = dependent
                return self._displacement_residual(displacement)
            solved = least_squares(
                constraint, np.zeros(len(self.dependent_indices)), jac="3-point",
                xtol=1e-12, ftol=1e-12, gtol=1e-9, max_nfev=60,
            )
            displacement[list(self.dependent_indices)] = solved.x
            if np.max(np.abs(constraint(solved.x))) > 1e-3:
                raise ValueError("hard predicates are incompatible or their native-coordinate elimination did not converge")
        geometry = self.chart.geometry_at_displacement_angstrom(displacement)
        self._geometry_cache[key] = geometry.copy()
        return geometry

    def apply(self, values, systems):
        geometry = self.geometry(values)
        current = dict(systems)
        for system, masses in self.masses.items():
            tensor = np.asarray(self.model(system, geometry, masses), float)
            if (tensor.shape != (3, 3) or not np.all(np.isfinite(tensor))
                    or not np.allclose(tensor, tensor.T, atol=1e-8, rtol=1e-12)):
                raise ValueError("rotational tensor model must return a finite symmetric 3x3 tensor")
            abc = np.linalg.eigvalsh(tensor)[::-1]
            rotor, spin = current[system]
            current[system] = (replace(rotor, A_MHz=abc[0], B_MHz=abc[1], C_MHz=abc[2]), spin)
        return current

    def predicate_residuals(self, values):
        geometry = self.geometry(values)
        q = evaluate_gic_values(self.definition, coordinates_angstrom=geometry)
        predicted = _predicate_values(self.predicates, self.labels, q, geometry)
        return (predicted - self.centers) * np.sqrt(self.weights)

    def residuals(self, values):
        # Exact constraints already reduce the native parameter space. They
        # are audited separately and must not add statistical information.
        return np.empty(0) if self.hard_predicates else self.predicate_residuals(values)

    def inequality_constraints(self, values):
        """Dimensionless nonnegative slacks for center +/- sigma hard limits.

        These limits carry no statistical information. In this separate list,
        sigma is the allowed half-width, in the usual predicate units.
        """
        if not self.bounded_predicates:
            return np.empty(0)
        geometry = self.geometry(values)
        q = evaluate_gic_values(self.definition, coordinates_angstrom=geometry)
        predicted = _predicate_values(self.bounded_predicates, self.labels, q, geometry)
        deviation = (predicted - self.bound_centers) * np.sqrt(self.bound_weights)
        return np.concatenate((1.0 - deviation, 1.0 + deviation))

    def describe(self, values):
        geometry = self.geometry(values)
        return dict(
            coordinate_definition=self.definition.backend,
            coordinate_names=list(self.parameter_names),
            hard_predicates=self.hard_predicates,
            dependent_native_coordinates=[self.labels[i] for i in self.dependent_indices],
            coordinates_angstrom=geometry.tolist(),
            initial_coordinates_angstrom=self.reference.tolist(),
            geometry_parameters=[asdict(row) for row in _geometry_parameters(
                self.atoms, geometry, initial_coords=self.reference,
            )],
            predicate_standardized_residuals=self.predicate_residuals(values).tolist(),
            predicates=[asdict(p) for p in self.predicates],
            exact_predicates=[asdict(p) for p in self.exact_predicates],
            exact_predicate_standardized_residuals=((_predicate_values(self.exact_predicates, self.labels,
                evaluate_gic_values(self.definition, coordinates_angstrom=geometry), geometry)
                - self.exact_centers) * np.sqrt(self.exact_weights)).tolist() if self.exact_predicates else [],
            bounded_predicates=[asdict(p) for p in self.bounded_predicates],
            inequality_constraint_slacks=self.inequality_constraints(values).tolist(),
            provenance=self.provenance,
            independent_rotational_constants=False,
        )

    def propagate_covariance(self, values, names, covariance):
        geometry = self.geometry(values)
        derivative = np.zeros((geometry.size, len(names)))
        for name in self.parameter_names:
            step = 1e-6
            plus, minus = dict(values), dict(values)
            plus[name] += step
            minus[name] -= step
            derivative[:, names.index(name)] = (
                self.geometry(plus).ravel() - self.geometry(minus).ravel()
            ) / (2 * step)
        return dict(
            convention="absolute spectral covariance and predicate sigmas; conditional on fixed QM model and centrifugal parameters",
            geometry_parameters=[asdict(row) for row in _geometry_parameters(
                self.atoms, geometry, initial_coords=self.reference,
                cartesian_from_parameters=derivative, covariance=np.asarray(covariance),
            )],
            cartesian_covariance_angstrom2=(derivative @ covariance @ derivative.T).tolist(),
        )


__all__ = ["SharedGeometrySpectralParameterization"]
