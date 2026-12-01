"""Typed, presentation-neutral parameter schemas for GA, MC and MD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ParameterField:
    key: str
    label: str
    kind: str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "kind": self.kind,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "step": self.step,
            "choices": list(self.choices),
            "help": self.help,
        }


_SCHEMAS = {
    "GENETIC_ALGORITHM": (
        ParameterField("acceleration", "Acceleratore", "choice", choices=("AUTO", "CPU", "GPU", "ANE")),
        ParameterField(
            "energy_level",
            "Livello energetico",
            "choice",
            choices=("GFN-FF", "GFN2-xTB", "ZAFF"),
            help="Valutatore LINK/ZAFF usato durante l'esplorazione; non modifica L0/L1.",
        ),
        ParameterField("population_size", "Popolazione", "integer", 4, 4096, 1),
        ParameterField(
            "offspring_size",
            "Discendenti per isola",
            "integer",
            1,
            4096,
            1,
            help="Numero di nuove strutture per generazione e per isola.",
        ),
        ParameterField("generations", "Generazioni", "integer", 1, 1_000_000, 1),
        ParameterField("islands", "Isole", "integer", 1, 64, 1),
        ParameterField(
            "maximum_evaluations",
            "Valutazioni massime",
            "integer",
            4,
            100_000_000,
            1,
            help="Limite rigido alle valutazioni LINK/ZAFF.",
        ),
        ParameterField("migration_interval", "Intervallo migrazione", "integer", 1, 10000, 1),
        ParameterField("seed", "Seed", "integer", 0, 2**32 - 1, 1),
    ),
    "MONTE_CARLO": (
        ParameterField("acceleration", "Acceleratore", "choice", choices=("AUTO", "CPU", "GPU", "ANE")),
        ParameterField(
            "energy_level",
            "Livello energetico",
            "choice",
            choices=("GFN-FF", "GFN2-xTB", "ZAFF"),
            help="Valutatore LINK/ZAFF usato durante l'esplorazione; non modifica L0/L1.",
        ),
        ParameterField("steps", "Passi", "integer", 1, 100_000_000, 1),
        ParameterField("walkers", "Walker", "integer", 1, 4096, 1),
        ParameterField("temperature_kelvin", "Temperatura (K)", "number", 0.1, 5000, 0.1),
        ParameterField("proposal_scale", "Scala proposta", "number", 1.0e-6, 1.0, 0.001),
        ParameterField("seed", "Seed", "integer", 0, 2**32 - 1, 1),
    ),
    "MOLECULAR_DYNAMICS": (
        ParameterField("acceleration", "Acceleratore", "choice", choices=("AUTO", "CPU", "GPU", "ANE")),
        ParameterField(
            "energy_level",
            "Livello energetico",
            "choice",
            choices=("ZAFF",),
            help="MIFUNE richiede un potenziale residente con gradiente analitico.",
        ),
        ParameterField("steps", "Passi", "integer", 1, 1_000_000_000, 1),
        ParameterField(
            "timestep_femtosecond",
            "Passo temporale (fs)",
            "number",
            0.001,
            5.0,
            0.001,
        ),
        ParameterField("temperature_kelvin", "Temperatura (K)", "number", 0.1, 5000, 0.1),
        ParameterField("ensemble", "Ensemble", "choice", choices=("NVE", "NVT", "NPT")),
        ParameterField(
            "connectivity_events", "Eventi di connettività", "choice",
            choices=("OFF", "ON"),
            help="Rileva eventi persistenti dagli ordini di legame GFN2 durante la dinamica flessibile.",
        ),
        ParameterField("sample_every", "Campiona ogni", "integer", 1, 1_000_000, 1),
        ParameterField(
            "checkpoint_every_steps",
            "Checkpoint ogni",
            "integer",
            1,
            10_000_000,
            1,
            help="Intervallo massimo tra checkpoint atomici MIFUNE.",
        ),
        ParameterField(
            "friction_per_femtosecond",
            "Attrito Langevin (fs⁻¹)",
            "number",
            1.0e-6,
            10.0,
            0.001,
        ),
        ParameterField("pressure_atm", "Pressione (atm)", "number", 0.0, 10000.0, 0.1),
        ParameterField(
            "surface_tension_millinewton_per_meter",
            "Tensione superficiale (mN/m)",
            "number",
            0.0,
            10000.0,
            0.01,
        ),
        ParameterField(
            "cell_move_every_steps",
            "Proposta di cella ogni passi",
            "integer",
            1,
            10_000_000,
            1,
        ),
        ParameterField(
            "cell_equilibration_steps",
            "Adattamento cella fino al passo",
            "integer",
            0,
            1_000_000_000,
            1,
        ),
        ParameterField(
            "maximum_log_volume_step",
            "Ampiezza log-volume",
            "number",
            1.0e-5,
            0.05,
            0.0001,
        ),
        ParameterField(
            "maximum_log_shape_step",
            "Ampiezza log-shape",
            "number",
            0.0,
            0.05,
            0.0001,
        ),
        ParameterField(
            "shape_move_probability",
            "Probabilità proposta di forma",
            "number",
            0.0,
            1.0,
            0.01,
        ),
        ParameterField(
            "target_volume_acceptance",
            "Accettazione target volume",
            "number",
            0.01,
            0.99,
            0.01,
        ),
        ParameterField(
            "target_shape_acceptance",
            "Accettazione target forma",
            "number",
            0.01,
            0.99,
            0.01,
        ),
        ParameterField(
            "charge_coupling",
            "Accoppiamento cariche QM/MM--ASC",
            "choice",
            choices=("OFF", "SCF", "EXTENDED_LAGRANGIAN"),
            help=(
                "Aggiorna le cariche del soluto con MATRIX-GFN2 a ogni geometria e "
                "richiude risposta MM e ASC mediante SCF o Lagrangiana estesa."
            ),
        ),
        ParameterField(
            "qm_charge_backend",
            "Backend cariche QM",
            "choice",
            choices=("MATRIX-GFN2",),
        ),
        ParameterField(
            "solvent_charge_response",
            "Polarizzazione solvente",
            "choice",
            choices=("LOCAL_HBOND_CLOSED_FORM",),
        ),
        ParameterField(
            "boundary_charge_correction",
            "Correzione cariche al bordo",
            "choice",
            choices=("ELLIPSOIDAL_MISSING_COORDINATION_C2",),
        ),
        ParameterField(
            "charge_update_every_steps",
            "Aggiorna cariche ogni passi",
            "integer",
            1,
            1000,
            1,
        ),
        ParameterField(
            "charge_scf_tolerance_e",
            "Tolleranza SCF cariche (e)",
            "number",
            1.0e-12,
            1.0e-2,
            1.0e-8,
        ),
        ParameterField(
            "charge_scf_maximum_iterations",
            "Iterazioni SCF cariche",
            "integer",
            1,
            10000,
            1,
        ),
        ParameterField(
            "charge_scf_mixing",
            "Mixing SCF cariche",
            "number",
            1.0e-3,
            1.0,
            0.01,
        ),
        ParameterField(
            "charge_frequency_per_femtosecond",
            "Frequenza cariche ausiliarie (fs⁻¹)",
            "number",
            1.0e-4,
            10.0,
            0.001,
        ),
        ParameterField(
            "charge_friction_per_femtosecond",
            "Attrito cariche ausiliarie (fs⁻¹)",
            "number",
            0.0,
            10.0,
            0.001,
        ),
        ParameterField(
            "charge_fictitious_mass",
            "Massa fittizia cariche",
            "number",
            1.0e-6,
            1.0e12,
            1.0,
        ),
        ParameterField(
            "charge_temperature_kelvin",
            "Temperatura cariche ausiliarie (K)",
            "number",
            0.0,
            5000.0,
            0.1,
        ),
        ParameterField("seed", "Seed", "integer", 0, 2**32 - 1, 1),
    ),
}


def parameter_schema(sampler: str) -> list[dict[str, Any]]:
    try:
        fields = _SCHEMAS[str(sampler)]
    except KeyError as exc:
        raise ValueError(f"unsupported sampler parameter schema: {sampler}") from exc
    return [field.to_dict() for field in fields]


def validate_parameters(
    sampler: str,
    values: Mapping[str, Any],
    *,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    fields = {field.key: field for field in _SCHEMAS[str(sampler)]}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ValueError("parametri non riconosciuti: " + ", ".join(unknown))
    merged = dict(defaults)
    merged.update(values)
    for key, value in tuple(merged.items()):
        field = fields[key]
        if field.kind == "choice":
            normalized = str(value).strip().upper()
            if normalized not in field.choices:
                raise ValueError(f"{field.label}: scegli " + ", ".join(field.choices))
            merged[key] = normalized
            continue
        if isinstance(value, bool):
            raise ValueError(f"{field.label}: valore numerico non valido")
        try:
            number = int(value) if field.kind == "integer" else float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field.label}: valore numerico non valido") from exc
        if field.kind == "integer" and float(number) != float(value):
            raise ValueError(f"{field.label}: è richiesto un intero")
        if field.minimum is not None and number < field.minimum:
            raise ValueError(f"{field.label}: minimo {field.minimum:g}")
        if field.maximum is not None and number > field.maximum:
            raise ValueError(f"{field.label}: massimo {field.maximum:g}")
        merged[key] = number
    if sampler == "GENETIC_ALGORITHM":
        minimum = int(merged["population_size"]) * int(merged["islands"])
        if int(merged["maximum_evaluations"]) < minimum:
            raise ValueError(
                "Valutazioni massime deve coprire almeno la popolazione iniziale di tutte le isole"
            )
        if int(merged["islands"]) > 1 and "migration_interval" not in merged:
            merged["migration_interval"] = 10
    if sampler == "MOLECULAR_DYNAMICS":
        if merged["connectivity_events"] == "ON" and merged["ensemble"] == "NPT":
            raise ValueError("gli eventi di connettività richiedono dinamica cartesiana flessibile")
        merged.setdefault("sample_every", max(1, int(merged["steps"]) // 1000))
        if int(merged["sample_every"]) > int(merged["steps"]):
            raise ValueError("Campiona ogni non può superare il numero di passi")
        if merged["ensemble"] in {"NVT", "NPT"}:
            merged.setdefault("friction_per_femtosecond", 0.01)
        else:
            merged.pop("friction_per_femtosecond", None)
        npt_keys = {
            "pressure_atm",
            "surface_tension_millinewton_per_meter",
            "cell_move_every_steps",
            "cell_equilibration_steps",
            "maximum_log_volume_step",
            "maximum_log_shape_step",
            "shape_move_probability",
            "target_volume_acceptance",
            "target_shape_acceptance",
        }
        if merged["ensemble"] == "NPT":
            if int(merged["cell_move_every_steps"]) > int(merged["steps"]):
                raise ValueError("Proposta di cella ogni passi non può superare il numero di passi")
            if int(merged["cell_equilibration_steps"]) > int(merged["steps"]):
                raise ValueError(
                    "Adattamento cella fino al passo non può superare il numero di passi"
                )
        else:
            for key in npt_keys:
                merged.pop(key, None)
        charge_mode = str(merged.get("charge_coupling", "OFF"))
        common_charge_keys = {
            "qm_charge_backend",
            "solvent_charge_response",
            "boundary_charge_correction",
            "charge_update_every_steps",
        }
        scf_charge_keys = {
            "charge_scf_tolerance_e",
            "charge_scf_maximum_iterations",
            "charge_scf_mixing",
        }
        extended_charge_keys = {
            "charge_frequency_per_femtosecond",
            "charge_friction_per_femtosecond",
            "charge_fictitious_mass",
            "charge_temperature_kelvin",
        }
        if charge_mode == "OFF":
            for key in common_charge_keys | scf_charge_keys | extended_charge_keys:
                merged.pop(key, None)
        elif charge_mode == "SCF":
            for key in extended_charge_keys:
                merged.pop(key, None)
        elif charge_mode == "EXTENDED_LAGRANGIAN":
            for key in scf_charge_keys:
                merged.pop(key, None)
    return merged


__all__ = ["ParameterField", "parameter_schema", "validate_parameters"]
