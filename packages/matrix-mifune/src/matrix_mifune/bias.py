"""Analytic umbrella and well-tempered metadynamics biases for MIFUNE."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from matrix_chem import evaluate_collective_variables

from .cartesian import (
    KB_HARTREE_PER_KELVIN,
    AnalyticEvaluation,
    EnergyGradientEvaluator,
)

KCAL_MOL_PER_HARTREE = 627.5094740631


@dataclass(frozen=True)
class UmbrellaRestraint:
    """One harmonic umbrella on a named collective variable."""

    variable: str
    center: float
    force_constant_hartree: float
    period: float | None = None

    def __post_init__(self) -> None:
        if (
            not self.variable
            or not np.isfinite(self.center)
            or not np.isfinite(self.force_constant_hartree)
            or self.force_constant_hartree < 0.0
            or (
                self.period is not None
                and (not np.isfinite(self.period) or self.period <= 0.0)
            )
        ):
            raise ValueError("invalid harmonic umbrella restraint")

    def evaluate(self, value: float) -> tuple[float, float]:
        displacement = _periodic_displacement(
            float(value) - self.center,
            self.period,
        )
        return (
            0.5 * self.force_constant_hartree * displacement * displacement,
            self.force_constant_hartree * displacement,
        )


@dataclass(frozen=True)
class GaussianHill:
    """One multidimensional metadynamics hill."""

    center: tuple[float, ...]
    height_hartree: float
    step: int = 0

    def __post_init__(self) -> None:
        if (
            not self.center
            or any(not np.isfinite(value) for value in self.center)
            or not np.isfinite(self.height_hartree)
            or self.height_hartree < 0.0
            or int(self.step) < 0
        ):
            raise ValueError("invalid metadynamics hill")


class WellTemperedMetadynamics:
    """Restartable direct-hill well-tempered metadynamics.

    Hill evaluation is vectorized and discards centres farther than eight
    Gaussian widths in any non-periodic or minimum-image dimension.
    """

    def __init__(
        self,
        variables: Sequence[str],
        widths: Sequence[float],
        *,
        initial_height_hartree: float,
        deposition_stride: int,
        temperature_kelvin: float,
        bias_factor: float = 10.0,
        periods: Sequence[float | None] | None = None,
        hills: Sequence[GaussianHill] = (),
    ) -> None:
        self.variables = tuple(str(value) for value in variables)
        self.widths = np.asarray(tuple(float(value) for value in widths), dtype=float)
        self.initial_height_hartree = float(initial_height_hartree)
        self.deposition_stride = int(deposition_stride)
        self.temperature_kelvin = float(temperature_kelvin)
        self.bias_factor = float(bias_factor)
        self.periods = tuple(
            None if value is None else float(value)
            for value in (
                (None,) * len(self.variables) if periods is None else periods
            )
        )
        self.hills = list(hills)
        if (
            not self.variables
            or len(set(self.variables)) != len(self.variables)
            or self.widths.shape != (len(self.variables),)
            or np.any(~np.isfinite(self.widths))
            or np.any(self.widths <= 0.0)
            or not np.isfinite(self.initial_height_hartree)
            or self.initial_height_hartree <= 0.0
            or self.deposition_stride < 1
            or not np.isfinite(self.temperature_kelvin)
            or self.temperature_kelvin <= 0.0
            or not np.isfinite(self.bias_factor)
            or self.bias_factor <= 1.0
            or len(self.periods) != len(self.variables)
            or any(
                period is not None and (not np.isfinite(period) or period <= 0.0)
                for period in self.periods
            )
            or any(len(hill.center) != len(self.variables) for hill in self.hills)
        ):
            raise ValueError("invalid well-tempered metadynamics definition")

    def evaluate(self, values: Sequence[float]) -> tuple[float, np.ndarray]:
        point = np.asarray(values, dtype=float)
        if point.shape != self.widths.shape or np.any(~np.isfinite(point)):
            raise ValueError("metadynamics values have the wrong shape")
        if not self.hills:
            return 0.0, np.zeros_like(point)
        centers = np.asarray([hill.center for hill in self.hills], dtype=float)
        heights = np.asarray([hill.height_hartree for hill in self.hills], dtype=float)
        displacement = point[None, :] - centers
        for index, period in enumerate(self.periods):
            if period is not None:
                displacement[:, index] = (
                    displacement[:, index] + 0.5 * period
                ) % period - 0.5 * period
        scaled = displacement / self.widths[None, :]
        active = np.all(np.abs(scaled) <= 8.0, axis=1)
        if not np.any(active):
            return 0.0, np.zeros_like(point)
        displacement = displacement[active]
        scaled = scaled[active]
        contributions = heights[active] * np.exp(-0.5 * np.sum(scaled * scaled, axis=1))
        energy = float(np.sum(contributions))
        derivative = np.sum(
            -contributions[:, None]
            * displacement
            / (self.widths[None, :] * self.widths[None, :]),
            axis=0,
        )
        return energy, derivative

    def deposit(self, values: Sequence[float], *, step: int) -> bool:
        if int(step) <= 0 or int(step) % self.deposition_stride:
            return False
        point = tuple(float(value) for value in values)
        current_bias, _derivative = self.evaluate(point)
        delta_temperature = (self.bias_factor - 1.0) * self.temperature_kelvin
        tempering = np.exp(
            -current_bias / (KB_HARTREE_PER_KELVIN * delta_temperature)
        )
        self.hills.append(
            GaussianHill(
                point,
                float(self.initial_height_hartree * tempering),
                int(step),
            )
        )
        return True

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.well_tempered_metadynamics.v1",
            "variables": list(self.variables),
            "widths": self.widths.tolist(),
            "initial_height_hartree": self.initial_height_hartree,
            "deposition_stride": self.deposition_stride,
            "temperature_kelvin": self.temperature_kelvin,
            "bias_factor": self.bias_factor,
            "periods": list(self.periods),
            "hills": [
                {
                    "center": list(hill.center),
                    "height_hartree": hill.height_hartree,
                    "step": hill.step,
                }
                for hill in self.hills
            ],
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if state.get("schema") != "matrix.mifune.well_tempered_metadynamics.v1":
            raise ValueError("unsupported metadynamics checkpoint")
        if (
            tuple(str(value) for value in state.get("variables", ())) != self.variables
            or not np.allclose(
                np.asarray(state.get("widths", ()), dtype=float),
                self.widths,
                rtol=0.0,
                atol=0.0,
            )
        ):
            raise ValueError("metadynamics checkpoint uses another CV contract")
        raw_hills = state.get("hills", ())
        if not isinstance(raw_hills, Sequence):
            raise ValueError("invalid metadynamics hill checkpoint")
        loaded: list[GaussianHill] = []
        for index, item in enumerate(raw_hills):
            if not isinstance(item, Mapping):
                continue
            loaded.append(
                GaussianHill(
                    tuple(float(value) for value in item["center"]),
                    float(item["height_hartree"]),
                    int(item.get("step", (index + 1) * self.deposition_stride)),
                )
            )
        self.hills = loaded


class CollectiveVariableBiasedEvaluator:
    """Add analytic CV biases to any MIFUNE energy-gradient evaluator."""

    def __init__(
        self,
        evaluator: EnergyGradientEvaluator,
        collective_variables: Sequence[Mapping[str, object]],
        *,
        umbrellas: Sequence[UmbrellaRestraint] = (),
        metadynamics: Sequence[WellTemperedMetadynamics] = (),
    ) -> None:
        self.evaluator = evaluator
        self.collective_variables = tuple(dict(item) for item in collective_variables)
        self.umbrellas = tuple(umbrellas)
        self.metadynamics = tuple(metadynamics)
        names = tuple(str(item.get("name", "")) for item in self.collective_variables)
        referenced = {
            restraint.variable for restraint in self.umbrellas
        } | {
            name for bias in self.metadynamics for name in bias.variables
        }
        if (
            not names
            or len(set(names)) != len(names)
            or any(not name for name in names)
            or not referenced.issubset(set(names))
        ):
            raise ValueError("biases must reference uniquely named collective variables")
        self.last_physical_energy_hartree: float | None = None
        self.last_bias_energy_hartree: float | None = None
        self.last_collective_variables: dict[str, float] = {}

    @property
    def mifune_capabilities(self) -> object:
        """Preserve the wrapped evaluator's audited acceleration contract."""

        from .capabilities import evaluator_capabilities

        return evaluator_capabilities(self.evaluator)

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        physical = self.evaluator.energy_gradient(coordinates_bohr)
        variables = evaluate_collective_variables(
            self.collective_variables,
            coordinates_bohr,
            coordinate_unit="bohr",
            require_gradient=True,
        )
        values = {item.name: item.value for item in variables}
        derivatives = {item.name: item.gradient_per_angstrom for item in variables}
        coefficients = {name: 0.0 for name in values}
        bias_energy = 0.0
        for restraint in self.umbrellas:
            energy, derivative = restraint.evaluate(values[restraint.variable])
            bias_energy += energy
            coefficients[restraint.variable] += derivative
        for bias in self.metadynamics:
            energy, derivative = bias.evaluate(
                tuple(values[name] for name in bias.variables)
            )
            bias_energy += energy
            for name, component in zip(bias.variables, derivative, strict=True):
                coefficients[name] += float(component)
        gradient = physical.gradient_hartree_per_bohr.copy()
        for name, coefficient in coefficients.items():
            cv_gradient = derivatives[name]
            if cv_gradient is None:
                raise ValueError(f"collective variable lacks an analytic gradient: {name}")
            # dCV/dbohr = dCV/dangstrom * dangstrom/dbohr.
            gradient += coefficient * cv_gradient * 0.529177210903
        self.last_physical_energy_hartree = float(physical.energy_hartree)
        self.last_bias_energy_hartree = float(bias_energy)
        self.last_collective_variables = values
        return AnalyticEvaluation(
            float(physical.energy_hartree + bias_energy),
            gradient,
        )

    def bond_order_matrix(self, coordinates_bohr: np.ndarray) -> np.ndarray:
        """Forward bond-order requests to the physical evaluator."""

        provider = getattr(self.evaluator, "bond_order_matrix", None)
        if provider is None:
            raise TypeError("the wrapped evaluator does not provide bond orders")
        return np.asarray(provider(coordinates_bohr), dtype=float)

    def on_step_complete(self, state: object) -> object:
        """Deposit hills after a complete accepted MD step."""

        if not self.metadynamics:
            return state
        coordinates = (
            np.asarray(state.atomic_coordinates_bohr(), dtype=float)
            if hasattr(state, "atomic_coordinates_bohr")
            else np.asarray(state.coordinates_bohr, dtype=float)
        )
        variables = evaluate_collective_variables(
            self.collective_variables,
            coordinates,
            coordinate_unit="bohr",
            require_gradient=False,
        )
        values = {item.name: item.value for item in variables}
        deposited = False
        for bias in self.metadynamics:
            deposited = (
                bias.deposit(
                tuple(values[name] for name in bias.variables),
                step=int(state.step),
            )
                or deposited
            )
        if not deposited:
            return state
        fields = getattr(state, "__dataclass_fields__", {})
        replacements: dict[str, object] = {}
        if "energy_hartree" in fields:
            replacements["energy_hartree"] = None
        if "gradient_hartree_per_bohr" in fields:
            replacements["gradient_hartree_per_bohr"] = None
        if "atomic_gradient_hartree_per_bohr" in fields:
            replacements["atomic_gradient_hartree_per_bohr"] = None
        return replace(state, **replacements) if replacements else state

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.collective_variable_bias.v1",
            "metadynamics": [bias.state_dict() for bias in self.metadynamics],
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if state.get("schema") != "matrix.mifune.collective_variable_bias.v1":
            raise ValueError("unsupported collective-variable bias checkpoint")
        raw = state.get("metadynamics", ())
        if not isinstance(raw, Sequence) or len(raw) != len(self.metadynamics):
            raise ValueError("metadynamics checkpoint count differs")
        for bias, saved in zip(self.metadynamics, raw, strict=True):
            if not isinstance(saved, Mapping):
                raise ValueError("invalid metadynamics checkpoint")
            bias.load_state_dict(saved)


def biased_evaluator_from_config(
    evaluator: EnergyGradientEvaluator,
    config: Mapping[str, object],
) -> CollectiveVariableBiasedEvaluator:
    """Build the common MD bias wrapper from a JSON-compatible contract."""

    raw_variables = config.get("collective_variables", config.get("features"))
    if not isinstance(raw_variables, list) or not raw_variables or any(
        not isinstance(item, Mapping) for item in raw_variables
    ):
        raise ValueError("biased dynamics needs a collective_variables/features list")
    raw_biases = config.get("biases")
    if not isinstance(raw_biases, list) or not raw_biases:
        raise ValueError("biased dynamics needs a non-empty biases list")
    umbrellas: list[UmbrellaRestraint] = []
    metadynamics: list[WellTemperedMetadynamics] = []
    for raw in raw_biases:
        if not isinstance(raw, Mapping):
            raise ValueError("each dynamics bias must be an object")
        kind = str(raw.get("kind", "")).strip().lower().replace("_", "-")
        if kind in {"umbrella", "harmonic-umbrella"}:
            if "force_constant_hartree" in raw:
                force_constant = float(raw["force_constant_hartree"])
            else:
                force_constant = (
                    float(raw["force_constant_kcal_mol"]) / KCAL_MOL_PER_HARTREE
                )
            umbrellas.append(
                UmbrellaRestraint(
                    str(raw["variable"]),
                    center=float(raw["center"]),
                    force_constant_hartree=force_constant,
                    period=(
                        None if raw.get("period") is None else float(raw["period"])
                    ),
                )
            )
        elif kind in {"metadynamics", "well-tempered-metadynamics"}:
            variables = raw.get("variables")
            widths = raw.get("widths")
            if not isinstance(variables, list) or not isinstance(widths, list):
                raise ValueError("metadynamics needs variables and widths lists")
            if "initial_height_hartree" in raw:
                height = float(raw["initial_height_hartree"])
            else:
                height = (
                    float(raw["initial_height_kcal_mol"]) / KCAL_MOL_PER_HARTREE
                )
            raw_periods = raw.get("periods")
            if raw_periods is not None and not isinstance(raw_periods, list):
                raise ValueError("metadynamics periods must be a list")
            metadynamics.append(
                WellTemperedMetadynamics(
                    tuple(str(value) for value in variables),
                    tuple(float(value) for value in widths),
                    initial_height_hartree=height,
                    deposition_stride=int(raw.get("deposition_stride", 100)),
                    temperature_kelvin=float(raw["temperature_kelvin"]),
                    bias_factor=float(raw.get("bias_factor", 10.0)),
                    periods=(
                        None
                        if raw_periods is None
                        else tuple(
                            None if value is None else float(value)
                            for value in raw_periods
                        )
                    ),
                )
            )
        else:
            raise ValueError(f"unknown dynamics bias kind: {kind}")
    return CollectiveVariableBiasedEvaluator(
        evaluator,
        raw_variables,  # type: ignore[arg-type]
        umbrellas=umbrellas,
        metadynamics=metadynamics,
    )


def _periodic_displacement(value: float, period: float | None) -> float:
    if period is None:
        return float(value)
    return float((value + 0.5 * period) % period - 0.5 * period)
