from __future__ import annotations

import json
import os
from pathlib import Path

from matrix_core import (
    key_value_section_lines,
    parse_key_value_section,
    read_sectioned_lines,
    replace_section,
    section_content,
)

from .models import (
    KINETICS_SECTION_SCHEMA,
    KineticSpecies,
    KineticsSection,
    KineticsNetwork,
    ReactionChannel,
    SingleReactionResult,
)


def write_network_manifest(path: Path | str, network: KineticsNetwork) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = network.to_dict()
    for item in payload["species"]:
        item["xyzin"] = _portable_path(Path(item["xyzin"]), target.parent)
        item["dos_path"] = _portable_path(Path(item["dos_path"]), target.parent)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def read_network_manifest(path: Path | str) -> KineticsNetwork:
    target = Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    species = tuple(
        KineticSpecies(
            species_id=str(item["species_id"]),
            role=str(item["role"]),
            xyzin=_resolved_path(item["xyzin"], target.parent),
            dos_path=_resolved_path(item["dos_path"], target.parent),
            energy_cm1=float(item.get("energy_cm1", 0.0)),
        )
        for item in data.get("species", ())
    )
    reactions = tuple(
        ReactionChannel(
            reaction_id=str(item["reaction_id"]),
            reactant_id=str(item["reactant_id"]),
            transition_state_id=str(item["transition_state_id"]),
            product_id=str(item.get("product_id", "")),
            barrier_forward_cm1=float(item["barrier_forward_cm1"]),
            barrier_reverse_cm1=(
                None
                if item.get("barrier_reverse_cm1") is None
                else float(item["barrier_reverse_cm1"])
            ),
            barrier_reference=str(item.get("barrier_reference", "zero_point")),
            path_degeneracy=float(item.get("path_degeneracy", 1.0)),
            imaginary_frequency_cm1=(
                None
                if item.get("imaginary_frequency_cm1") is None
                else float(item["imaginary_frequency_cm1"])
            ),
            tunneling_model=str(item.get("tunneling_model", "none")),
            channel_model=str(item.get("channel_model", "tst_rrkm")),
            rate_unit=str(item.get("rate_unit", "s-1")),
            model_parameters=(
                None if item.get("model_parameters") is None else dict(item["model_parameters"])
            ),
        )
        for item in data.get("reactions", ())
    )
    return KineticsNetwork(
        network_id=str(data["network_id"]),
        species=species,
        reactions=reactions,
        energy_unit=str(data.get("energy_unit", "cm-1")),
        schema=str(data.get("schema", "matrix.kinetics.network.v1")),
    )


def write_kinetics_section(
    reactant_xyzin: Path | str,
    result: SingleReactionResult,
) -> None:
    reaction = result.reaction
    lines = key_value_section_lines(
        KINETICS_SECTION_SCHEMA,
        {
            "NETWORK_SCHEMA": result.network.schema,
            "NETWORK_ID": result.network.network_id,
            "NETWORK_MANIFEST": (
                None if result.manifest_path is None else str(result.manifest_path)
            ),
            "N_SPECIES": len(result.network.species),
            "N_REACTIONS": len(result.network.reactions),
            "ACTIVE_REACTION_ID": reaction.reaction_id,
            "REACTANT_ID": reaction.reactant_id,
            "PRODUCT_ID": reaction.product_id or None,
            "TRANSITION_STATE_ID": reaction.transition_state_id,
            "MODEL": "TST_RRKM",
            "CHANNEL_MODEL": reaction.channel_model,
            "RATE_UNIT": reaction.rate_unit,
            "BARRIER_FORWARD_CM1": reaction.barrier_forward_cm1,
            "BARRIER_REFERENCE": reaction.barrier_reference,
            "PATH_DEGENERACY": reaction.path_degeneracy,
            "TUNNELING_MODEL": reaction.tunneling_model,
            "IMAGINARY_FREQUENCY_CM1": reaction.imaginary_frequency_cm1,
            "T_K": result.temperature_K,
            "Q_REACTANT": result.q_reactant,
            "Q_TRANSITION_STATE": result.q_transition_state,
            "TUNNELING_FACTOR": result.tunneling_factor,
            "K_TST_S1": result.k_tst_s1,
            "RRKM_CSV": None if result.rrkm_csv is None else str(result.rrkm_csv),
        },
        key_order=(
            "NETWORK_SCHEMA", "NETWORK_ID", "NETWORK_MANIFEST", "N_SPECIES",
            "N_REACTIONS", "ACTIVE_REACTION_ID", "REACTANT_ID", "PRODUCT_ID",
            "TRANSITION_STATE_ID", "MODEL", "CHANNEL_MODEL", "RATE_UNIT",
            "BARRIER_FORWARD_CM1", "BARRIER_REFERENCE",
            "PATH_DEGENERACY", "TUNNELING_MODEL", "IMAGINARY_FREQUENCY_CM1",
            "T_K", "Q_REACTANT", "Q_TRANSITION_STATE", "TUNNELING_FACTOR",
            "K_TST_S1", "RRKM_CSV",
        ),
    )
    replace_section(Path(reactant_xyzin), "KINETICS", lines)


def read_kinetics_section(path: Path | str) -> KineticsSection:
    values = parse_key_value_section(
        section_content(read_sectioned_lines(Path(path)), "KINETICS")
    )
    return KineticsSection(
        network_id=values.get("NETWORK_ID", ""),
        network_manifest=_optional_path(values.get("NETWORK_MANIFEST")),
        active_reaction_id=values.get("ACTIVE_REACTION_ID", ""),
        reactant_id=values.get("REACTANT_ID", ""),
        product_id=values.get("PRODUCT_ID", ""),
        transition_state_id=values.get("TRANSITION_STATE_ID", ""),
        model=values.get("MODEL", ""),
        barrier_forward_cm1=_optional_float(values.get("BARRIER_FORWARD_CM1")),
        barrier_reference=values.get("BARRIER_REFERENCE", ""),
        path_degeneracy=_optional_float(values.get("PATH_DEGENERACY")),
        tunneling_model=values.get("TUNNELING_MODEL", ""),
        imaginary_frequency_cm1=_optional_float(values.get("IMAGINARY_FREQUENCY_CM1")),
        temperature_K=_optional_float(values.get("T_K")),
        k_tst_s1=_optional_float(values.get("K_TST_S1")),
        rrkm_csv=_optional_path(values.get("RRKM_CSV")),
        channel_model=values.get("CHANNEL_MODEL", values.get("MODEL", "")),
        rate_unit=values.get("RATE_UNIT", "s-1"),
        schema=values.get("SCHEMA", KINETICS_SECTION_SCHEMA),
    )


def _portable_path(path: Path, base: Path) -> str:
    absolute = path.expanduser().resolve()
    return os.path.relpath(absolute, base.expanduser().resolve())


def _resolved_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _optional_float(value: str | None) -> float | None:
    return None if value is None else float(value.replace("D", "E").replace("d", "e"))


def _optional_path(value: str | None) -> Path | None:
    return None if value is None or not value.strip() else Path(value)
