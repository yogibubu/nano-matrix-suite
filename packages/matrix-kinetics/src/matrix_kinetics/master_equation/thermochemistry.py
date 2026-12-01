"""Network thermochemistry from the existing molecular statistical owners.

Number-density standard states use molecules/cm^3. Internal spectra retain
ZPE once; supplied electronic energies specify the common absolute origin.
No equilibrium constant is inferred from a fitted kinetic coefficient.
"""

from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path
import hashlib
import numpy as np

from .states import HC_OVER_KB_CM_K


@dataclass(frozen=True)
class SpeciesThermochemistry:
    name: str
    temperatures_K: np.ndarray
    log_partition_per_cm3: np.ndarray
    enthalpy_kj_mol: np.ndarray
    entropy_j_mol_K: np.ndarray
    heat_capacity_j_mol_K: np.ndarray
    energy_reference: str
    standard_pressure_Pa: float
    provenance: dict

    def __post_init__(self):
        temperatures = np.asarray(self.temperatures_K, float)
        if (
            temperatures.ndim != 1
            or not temperatures.size
            or np.any(temperatures <= 0)
            or len(np.unique(temperatures)) != len(temperatures)
            or not self.name
            or not self.energy_reference
            or not np.isfinite(self.standard_pressure_Pa)
            or self.standard_pressure_Pa <= 0
        ):
            raise ValueError(
                "named thermochemistry, positive temperatures/pressure and reference required"
            )
        for name in (
            "temperatures_K",
            "log_partition_per_cm3",
            "enthalpy_kj_mol",
            "entropy_j_mol_K",
            "heat_capacity_j_mol_K",
        ):
            value = np.array(getattr(self, name), float, copy=True)
            if value.shape != temperatures.shape or not np.all(np.isfinite(value)):
                raise ValueError("matching finite thermochemical arrays required")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "provenance", dict(self.provenance))

    @classmethod
    def from_xyzin(
        cls,
        name,
        xyzin,
        statistics,
        *,
        electronic_energy_cm,
        energy_reference,
        standard_pressure_Pa=100000.0,
    ):
        """Combine shared THERMO statistical/translation/rotation contributions.

        ``statistics`` is the actual completed vibrational statistical result,
        including any SAM/LAM/rotation convolution already performed upstream.
        A rotation sector is added only if it is absent from that inventory.
        """
        from matrix_chem import Phy, get_physical_constants
        from matrix_thermo.pipeline import thermo_pipeline

        target = Path(xyzin)
        temperatures = np.asarray(
            statistics["temperatures_K"]
            if isinstance(statistics, Mapping)
            else statistics.temperatures_K,
            float,
        )
        if (
            temperatures.ndim != 1
            or not temperatures.size
            or not np.all(np.isfinite(temperatures))
            or np.any(temperatures <= 0)
        ):
            raise ValueError("positive finite statistical temperatures required")
        if not np.isfinite(electronic_energy_cm):
            raise ValueError("finite electronic energy on the declared common reference required")
        if not np.isfinite(standard_pressure_Pa) or standard_pressure_Pa <= 0:
            raise ValueError("positive finite standard pressure required")
        constants = get_physical_constants()
        kb = constants[Phy.BOLTZMANN]
        gas = kb * constants[Phy.AVOGADRO]
        offset_kj = gas * HC_OVER_KB_CM_K * electronic_energy_cm / 1000
        rows = []
        for temperature in temperatures:
            owner = thermo_pipeline(
                target,
                report=False,
                write_section=False,
                statistical_states=statistics,
                temperature_K=float(temperature),
                pressure_atm=standard_pressure_Pa / 101325.0,
            )
            internal = owner.vibrational
            rotation = owner.rotational
            includes_rotation = internal.diagnostics["includes_rotation"]
            if not owner.total.available:
                raise ValueError("a required shared thermochemical contribution is unavailable")
            logq = owner.translational.diagnostics["lnQ"] + internal.diagnostics["log_partition"]
            if rotation is not None:
                if rotation.Q_dimless is None or rotation.Q_dimless <= 0:
                    raise ValueError("a qualified positive rotational partition is required")
                logq += np.log(rotation.Q_dimless)
            number_density = standard_pressure_Pa / (kb * temperature) * 1e-6
            logq += np.log(number_density) - HC_OVER_KB_CM_K * electronic_energy_cm / temperature
            rows.append(
                (
                    logq,
                    offset_kj + owner.total.H_kJmol,
                    owner.total.S_JmolK,
                    owner.total.Cp_JmolK,
                )
            )
        return cls(
            name,
            temperatures,
            *np.asarray(rows).T,
            energy_reference,
            standard_pressure_Pa,
            dict(
                xyzin_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                owner="matrix_thermo.pipeline.thermo_pipeline",
                electronic_energy_cm=float(electronic_energy_cm),
                internal_origin="supplied statistical spectrum including its ZPE",
                rotation_added=not includes_rotation,
            ),
        )


def network_thermochemistry(species, reactions):
    """Compute dimensioned Kc and dimensionless standard-state Kp for each channel.

    Stoichiometry is positive for products and negative for reagents. With
    molecule/cm^3 concentrations, Kc carries that density to delta_nu; Kp is
    dimensionless at the explicitly common pressure. Isomerization Kc is
    dimensionless. Every channel must conserve its independently supplied
    molecular identity upstream.
    """
    from matrix_chem import Phy, get_physical_constants

    records = dict(species)
    if not records or any(
        not isinstance(v, SpeciesThermochemistry) or k != v.name for k, v in records.items()
    ):
        raise ValueError("named shared species thermochemistry required")
    first = next(iter(records.values()))
    temperatures = first.temperatures_K
    for item in records.values():
        if (
            item.energy_reference != first.energy_reference
            or item.standard_pressure_Pa != first.standard_pressure_Pa
            or not np.array_equal(item.temperatures_K, temperatures)
        ):
            raise ValueError(
                "all species must share temperatures, pressure and absolute energy reference"
            )
    constants = get_physical_constants()
    kb = constants[Phy.BOLTZMANN]
    gas = kb * constants[Phy.AVOGADRO]
    density = first.standard_pressure_Pa / (kb * temperatures) * 1e-6
    output = {}
    for name, stoichiometry in reactions.items():
        if (
            not name
            or not stoichiometry
            or set(stoichiometry) - set(records)
            or not all(np.isscalar(v) and np.isfinite(v) and v != 0 for v in stoichiometry.values())
            or not any(v > 0 for v in stoichiometry.values())
            or not any(v < 0 for v in stoichiometry.values())
        ):
            raise ValueError(
                "named reaction with finite signed known-species stoichiometry required"
            )
        delta = sum(stoichiometry.values())
        logkc = sum(nu * records[key].log_partition_per_cm3 for key, nu in stoichiometry.items())
        logkp = logkc - delta * np.log(density)
        dh = sum(nu * records[key].enthalpy_kj_mol for key, nu in stoichiometry.items())
        ds = sum(nu * records[key].entropy_j_mol_K for key, nu in stoichiometry.items())
        output[name] = dict(
            log_Kc=logkc,
            log_Kp=logkp,
            delta_nu=delta,
            concentration_unit="molecule/cm^3",
            delta_G_standard_kj_mol=-gas * temperatures * logkp / 1000,
            delta_H_standard_kj_mol=dh,
            delta_S_standard_j_mol_K=ds,
        )
    return dict(
        schema="matrix.kinetics.master_equation.thermochemistry.v1",
        temperatures_K=temperatures,
        standard_pressure_Pa=first.standard_pressure_Pa,
        energy_reference=first.energy_reference,
        reactions=output,
    )
