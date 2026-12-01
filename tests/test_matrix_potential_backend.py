from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pytest

from matrix_engines import (
    DerivativeOrder,
    PotentialBackendRegistry,
    PotentialCapabilities,
    PotentialEvaluation,
    PotentialSystem,
    evaluate_session,
)


@dataclass
class _Session:
    system: PotentialSystem
    calls: list[str]
    backend_name: str = "resident-test"
    model_identifier: str = "quadratic"
    capabilities: PotentialCapabilities = PotentialCapabilities(
        maximum_derivative_order=DerivativeOrder.HESSIAN,
        batch=True,
        resident=True,
        thread_safe=True,
    )

    def _result(
        self,
        coordinates_angstrom: np.ndarray,
        order: DerivativeOrder,
    ) -> PotentialEvaluation:
        flat = np.asarray(coordinates_angstrom, dtype=float).reshape(-1)
        energy = 0.5 * float(flat @ flat)
        gradient = flat if order >= DerivativeOrder.GRADIENT else None
        hessian = np.eye(len(flat)) if order >= DerivativeOrder.HESSIAN else None
        return PotentialEvaluation(
            energy_hartree=energy,
            gradient_hartree_per_bohr=gradient,
            hessian_hartree_per_bohr2=hessian,
            derivative_order=order,
            backend=self.backend_name,
            model=self.model_identifier,
        )

    def energy(self, coordinates_angstrom: np.ndarray) -> PotentialEvaluation:
        self.calls.append("energy")
        return self._result(coordinates_angstrom, DerivativeOrder.ENERGY)

    def energy_gradient(self, coordinates_angstrom: np.ndarray) -> PotentialEvaluation:
        self.calls.append("gradient")
        return self._result(coordinates_angstrom, DerivativeOrder.GRADIENT)

    def energy_gradient_hessian(
        self,
        coordinates_angstrom: np.ndarray,
    ) -> PotentialEvaluation:
        self.calls.append("hessian")
        return self._result(coordinates_angstrom, DerivativeOrder.HESSIAN)

    def evaluate_batch(
        self,
        geometries_angstrom,
        *,
        derivative_order=DerivativeOrder.ENERGY,
    ):
        return tuple(
            evaluate_session(self, geometry, derivative_order=derivative_order)
            for geometry in geometries_angstrom
        )


@dataclass(frozen=True)
class _Backend:
    name: str = "resident-test"

    def prepare(
        self,
        system: PotentialSystem,
        *,
        model: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> _Session:
        assert model in {None, "quadratic"}
        assert options is None or not options
        return _Session(system=system, calls=[])


def test_explicit_derivative_paths_never_promote_work():
    session = _Backend().prepare(PotentialSystem(("H", "H")))
    coordinates = np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)))

    energy = evaluate_session(
        session,
        coordinates,
        derivative_order=DerivativeOrder.ENERGY,
    )
    gradient = evaluate_session(
        session,
        coordinates,
        derivative_order=DerivativeOrder.GRADIENT,
    )
    hessian = evaluate_session(
        session,
        coordinates,
        derivative_order=DerivativeOrder.HESSIAN,
    )

    assert session.calls == ["energy", "gradient", "hessian"]
    assert energy.gradient_hartree_per_bohr is None
    assert gradient.gradient_hartree_per_bohr is not None
    assert gradient.hessian_hartree_per_bohr2 is None
    assert hessian.hessian_hartree_per_bohr2 is not None


def test_registry_is_lazy_and_aliases_do_not_change_canonical_backend():
    created = []
    registry = PotentialBackendRegistry()

    def factory():
        created.append(True)
        return _Backend()

    registry.register("resident-test", factory, aliases=("legacy-test",))
    assert created == []
    assert registry.canonical_name("legacy_test") == "resident-test"
    assert registry.create("legacy-test").name == "resident-test"
    assert created == [True]


def test_capability_and_shape_fail_closed():
    system = PotentialSystem(("H",))
    session = _Session(
        system=system,
        calls=[],
        capabilities=PotentialCapabilities(
            maximum_derivative_order=DerivativeOrder.ENERGY
        ),
    )
    with pytest.raises(ValueError, match="does not support"):
        evaluate_session(
            session,
            np.zeros((1, 3)),
            derivative_order=DerivativeOrder.GRADIENT,
        )
    with pytest.raises(ValueError, match="dimension"):
        PotentialEvaluation(
            energy_hartree=0.0,
            gradient_hartree_per_bohr=np.zeros(6),
            derivative_order=DerivativeOrder.GRADIENT,
        ).validate_for_system(system)
