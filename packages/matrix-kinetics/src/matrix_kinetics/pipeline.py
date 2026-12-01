from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path

from matrix_core import read_basic_section
from matrix_rovib import read_dos_binned, read_vibrational_section

from .contracts import write_kinetics_section, write_network_manifest
from .models import (
    KineticSpecies,
    KineticsNetwork,
    ReactionChannel,
    SingleReactionResult,
)
from .rates import (
    canonical_tst_rate,
    partition_function_from_binned_dos,
    rrkm_microcanonical_rates,
    wigner_tunneling_factor,
)


def run_single_reaction(
    reactant_xyzin: Path | str,
    transition_state_xyzin: Path | str,
    *,
    reactant_dos: Path | str,
    transition_state_dos: Path | str,
    barrier_cm1: float,
    temperature_K: float | None = None,
    network_id: str = "network-1",
    reaction_id: str = "R1",
    reactant_id: str = "R",
    transition_state_id: str = "TS1",
    product_id: str = "P",
    path_degeneracy: float = 1.0,
    tunneling_model: str = "none",
    barrier_reference: str = "zero_point",
    imaginary_frequency_cm1: float | None = None,
    rrkm_csv: Path | str | None = None,
    manifest: Path | str | None = None,
    report: Path | str | None = None,
    write_section: bool = True,
) -> SingleReactionResult:
    reactant_path = Path(reactant_xyzin)
    ts_path = Path(transition_state_xyzin)
    reactant_dos_path = Path(reactant_dos)
    ts_dos_path = Path(transition_state_dos)
    for label, path in (
        ("reactant xyzin", reactant_path),
        ("transition-state xyzin", ts_path),
        ("reactant DOS", reactant_dos_path),
        ("transition-state DOS", ts_dos_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if barrier_cm1 < 0.0:
        raise ValueError("forward barrier must be non-negative")
    if barrier_reference != "zero_point":
        raise ValueError(
            "RRKM currently requires a zero-point-referenced barrier (E0 in cm-1)"
        )
    reactant_vib = read_vibrational_section(reactant_path)
    if any(value < 0.0 for value in reactant_vib.frequencies_cm1):
        raise ValueError("reactant well must not contain imaginary frequencies")
    ts_vib = read_vibrational_section(ts_path)
    negative_modes = tuple(value for value in ts_vib.frequencies_cm1 if value < 0.0)
    inferred_imaginary = (
        abs(float(negative_modes[0])) if len(negative_modes) == 1 else None
    )
    imaginary = (
        abs(float(imaginary_frequency_cm1))
        if imaginary_frequency_cm1 is not None
        else inferred_imaginary
    )
    model = tunneling_model.strip().lower()
    if len(negative_modes) > 1:
        raise ValueError("transition-state xyzin contains more than one imaginary frequency")
    if inferred_imaginary is None and imaginary_frequency_cm1 is None:
        raise ValueError(
            "single-reaction TST/RRKM requires one transition-state imaginary frequency"
        )
    if model not in {"none", "wigner"}:
        raise ValueError("supported tunneling models are: none, wigner")
    if model == "wigner" and imaginary is None:
        raise ValueError("Wigner tunneling requires one TS imaginary frequency")
    T = float(
        temperature_K
        if temperature_K is not None
        else read_basic_section(reactant_path).temperature_K
    )
    reactant_bins, reactant_emin, reactant_bin = read_dos_binned(reactant_dos_path)
    ts_bins, ts_emin, ts_bin = read_dos_binned(ts_dos_path)
    if not reactant_bins or not ts_bins:
        raise ValueError("TST/RRKM requires non-empty reactant and transition-state DOS")
    if not math.isclose(reactant_bin, ts_bin, rel_tol=1.0e-10, abs_tol=1.0e-12):
        raise ValueError("reactant and transition-state DOS must use the same energy grain")
    if not math.isclose(reactant_emin, ts_emin, rel_tol=1.0e-10, abs_tol=1.0e-12):
        raise ValueError("reactant and transition-state DOS must use the same energy zero")
    q_reactant = partition_function_from_binned_dos(
        reactant_bins,
        emin_cm1=reactant_emin,
        bin_cm1=reactant_bin,
        temperature_K=T,
    )
    q_ts = partition_function_from_binned_dos(
        ts_bins,
        emin_cm1=ts_emin,
        bin_cm1=ts_bin,
        temperature_K=T,
    )
    tunneling = 1.0 if model == "none" else wigner_tunneling_factor(imaginary, T)
    k_tst = canonical_tst_rate(
        q_reactant,
        q_ts,
        barrier_cm1,
        T,
        path_degeneracy=path_degeneracy,
        tunneling_factor=tunneling,
    )
    rrkm = rrkm_microcanonical_rates(
        reactant_bins,
        ts_bins,
        reactant_emin_cm1=reactant_emin,
        reactant_bin_cm1=reactant_bin,
        ts_emin_cm1=ts_emin,
        ts_bin_cm1=ts_bin,
        barrier_cm1=barrier_cm1,
        path_degeneracy=path_degeneracy,
    )
    species = (
        KineticSpecies(reactant_id, "well", reactant_path, reactant_dos_path, 0.0),
        KineticSpecies(
            transition_state_id,
            "transition_state",
            ts_path,
            ts_dos_path,
            float(barrier_cm1),
        ),
    )
    reaction = ReactionChannel(
        reaction_id=reaction_id,
        reactant_id=reactant_id,
        transition_state_id=transition_state_id,
        product_id=product_id,
        barrier_forward_cm1=float(barrier_cm1),
        barrier_reference=barrier_reference,
        path_degeneracy=float(path_degeneracy),
        imaginary_frequency_cm1=imaginary,
        tunneling_model=model,
    )
    network = KineticsNetwork(network_id, species, (reaction,))
    csv_path = None if rrkm_csv is None else _write_rrkm_csv(rrkm_csv, rrkm)
    manifest_path = None if manifest is None else write_network_manifest(manifest, network)
    result = SingleReactionResult(
        network=network,
        reaction=reaction,
        temperature_K=T,
        q_reactant=q_reactant,
        q_transition_state=q_ts,
        tunneling_factor=tunneling,
        k_tst_s1=k_tst,
        rrkm=rrkm,
        rrkm_csv=csv_path,
        manifest_path=manifest_path,
    )
    report_path = None if report is None else _write_report(report, result)
    result = replace(result, report_path=report_path)
    if write_section:
        write_kinetics_section(reactant_path, result)
    return result


def _write_rrkm_csv(path, points) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("energy_cm-1", "available_ts_energy_cm-1", "log_rho_reactant_per_cm-1", "log_N_ts", "k_RRKM_s-1")
        )
        for point in points:
            writer.writerow(
                (
                    f"{point.energy_cm1:.8f}",
                    f"{point.available_ts_energy_cm1:.8f}",
                    f"{point.log_rho_reactant_per_cm1:.12e}",
                    "" if point.log_number_ts is None else f"{point.log_number_ts:.12e}",
                    f"{point.rate_s1:.12e}",
                )
            )
    return target


def _write_report(path, result: SingleReactionResult) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    reaction = result.reaction
    lines = [
        "MATRIX SINGLE-REACTION TST/RRKM",
        f"network_id = {result.network.network_id}",
        f"reaction_id = {reaction.reaction_id}",
        f"channel = {reaction.reactant_id} -> {reaction.product_id}",
        f"transition_state = {reaction.transition_state_id}",
        f"barrier_forward_cm1 = {reaction.barrier_forward_cm1:.12g}",
        f"barrier_reference = {reaction.barrier_reference}",
        f"temperature_K = {result.temperature_K:.12g}",
        f"path_degeneracy = {reaction.path_degeneracy:.12g}",
        f"tunneling_model = {reaction.tunneling_model}",
        f"tunneling_factor = {result.tunneling_factor:.12g}",
        f"Q_reactant = {result.q_reactant:.12g}",
        f"Q_transition_state = {result.q_transition_state:.12g}",
        f"k_TST_s-1 = {result.k_tst_s1:.12e}",
        f"rrkm_points = {len(result.rrkm)}",
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
