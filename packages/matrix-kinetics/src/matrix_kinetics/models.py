from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


NETWORK_SCHEMA = "matrix.kinetics.network.v1"
KINETICS_SECTION_SCHEMA = "oracle.xyz.kinetics.v1"


@dataclass(frozen=True)
class KineticSpecies:
    species_id: str
    role: str
    xyzin: Path
    dos_path: Path
    energy_cm1: float = 0.0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["xyzin"] = str(self.xyzin)
        data["dos_path"] = str(self.dos_path)
        return data


@dataclass(frozen=True)
class ReactionChannel:
    reaction_id: str
    reactant_id: str
    transition_state_id: str
    product_id: str = ""
    barrier_forward_cm1: float = 0.0
    barrier_reverse_cm1: float | None = None
    barrier_reference: str = "zero_point"
    path_degeneracy: float = 1.0
    imaginary_frequency_cm1: float | None = None
    tunneling_model: str = "none"
    channel_model: str = "tst_rrkm"
    rate_unit: str = "s-1"
    model_parameters: dict[str, float | str] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class KineticsNetwork:
    network_id: str
    species: tuple[KineticSpecies, ...]
    reactions: tuple[ReactionChannel, ...]
    energy_unit: str = "cm-1"
    schema: str = NETWORK_SCHEMA

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "network_id": self.network_id,
            "energy_unit": self.energy_unit,
            "species": [item.to_dict() for item in self.species],
            "reactions": [item.to_dict() for item in self.reactions],
        }


@dataclass(frozen=True)
class RRKMPoint:
    energy_cm1: float
    available_ts_energy_cm1: float
    log_rho_reactant_per_cm1: float
    log_number_ts: float | None
    rate_s1: float


@dataclass(frozen=True)
class SingleReactionResult:
    network: KineticsNetwork
    reaction: ReactionChannel
    temperature_K: float
    q_reactant: float
    q_transition_state: float
    tunneling_factor: float
    k_tst_s1: float
    rrkm: tuple[RRKMPoint, ...]
    rrkm_csv: Path | None = None
    manifest_path: Path | None = None
    report_path: Path | None = None


@dataclass(frozen=True)
class KineticsSection:
    network_id: str = ""
    network_manifest: Path | None = None
    active_reaction_id: str = ""
    reactant_id: str = ""
    product_id: str = ""
    transition_state_id: str = ""
    model: str = ""
    barrier_forward_cm1: float | None = None
    barrier_reference: str = ""
    path_degeneracy: float | None = None
    tunneling_model: str = ""
    imaginary_frequency_cm1: float | None = None
    temperature_K: float | None = None
    k_tst_s1: float | None = None
    rrkm_csv: Path | None = None
    channel_model: str = ""
    rate_unit: str = ""
    schema: str = KINETICS_SECTION_SCHEMA


@dataclass(frozen=True)
class CollisionRateResult:
    temperature_K: float
    reduced_mass_amu: float
    collision_radius_angstrom: float
    rate_cm3_molecule_s: float
    convention: str


@dataclass(frozen=True)
class GorinCaptureResult:
    temperature_K: float
    reduced_mass_amu: float
    c6: float
    rate_cm3_molecule_s: float
    convention: str = "matrix-reference"


@dataclass(frozen=True)
class NonadiabaticTSTResult:
    temperature_K: float
    crossing_energy_cm1: float
    landau_zener_probability: float
    rate_cm3_molecule_s: float
    convention: str = "matrix-reference"
