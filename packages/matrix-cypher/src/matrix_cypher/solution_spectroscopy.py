"""KEYMAKER handoff: completed sampling -> clusters -> reference/PMM spectra.

Electronic acquisition and anharmonic Hamiltonian construction remain owned
by their existing tools. Preparation lists the exact missing representative
calculations; assembly consumes their completed portable operator artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from .solvent import FastClusteringConfig, cluster_phase_space

REQUEST_SCHEMA = "matrix.cypher.solution_spectroscopy_request.v1"
PLAN_SCHEMA = "matrix.cypher.solution_spectroscopy_plan.v1"
RESULT_SCHEMA = "matrix.cypher.solution_spectroscopy_result.v1"
PROTOCOL_ID = "solution-anharmonic-ensemble-pmm.v1"


def _fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _probabilities(value, count, label):
    weights = np.asarray(value, float)
    if (weights.shape != (count,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1., atol=1e-10, rtol=0)):
        raise ValueError(f"{label} must be normalized physical probabilities; no implicit renormalization")
    return weights


def prepare_solution_spectroscopy(request):
    """Use CYPHER's existing clustering on each conditionally sampled conformer."""
    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError("unsupported solution spectroscopy request")
    scenario = request["scenario"]
    if scenario not in {"rigid_apolar", "flexible_apolar", "rigid_water", "flexible_water"}:
        raise ValueError("unknown solute/solvent scenario")
    temperature = float(request["temperature_K"])
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("finite nonnegative vibrational temperature required")
    environment = request["environment"]
    axes = np.asarray(environment["ellipsoid_semiaxes_angstrom"], float)
    if axes.shape != (3,) or not np.all(np.isfinite(axes)) or np.any(axes <= 0):
        raise ValueError("three positive ellipsoidal semiaxes required")
    for key, shape in (("ellipsoid_center_angstrom", (3,)), ("ellipsoid_orientation", (3, 3))):
        value = np.asarray(environment[key], float)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError("invalid ellipsoid centre or orientation")
    rotation = np.asarray(environment["ellipsoid_orientation"], float)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0) or np.linalg.det(rotation) < 0:
        raise ValueError("ellipsoid orientation must be a proper rotation")
    if scenario.endswith("water") and not environment.get("first_shell_quantum"):
        raise ValueError("water route requires a declared quantum first shell")
    conformers = request["conformers"]
    if not conformers or (scenario.startswith("rigid") and len(conformers) != 1):
        raise ValueError("rigid route needs one conformer; flexible route needs explicit basins")
    conformer_weights = _probabilities([c["probability"] for c in conformers], len(conformers), "conformer weights")
    names = [c["id"] for c in conformers]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("conformer identities must be distinct nonempty strings")
    groups = []
    for conformation, p_c in zip(conformers, conformer_weights, strict=True):
        descriptors = np.asarray(conformation["descriptors"], float)
        source = conformation["sampling"]
        if source.get("sampler") not in {"MD", "MC", "continuum_reference"} or not source.get("source_sha256"):
            raise ValueError("completed MD/MC or continuum source provenance required; GA counts are not populations")
        if scenario.endswith("water") and source["sampler"] != "MD":
            raise ValueError("this water protocol consumes conformer-conditioned MD")
        if source["sampler"] != "continuum_reference":
            sampled_temperature = float(source["temperature_K"])
            if not np.isfinite(sampled_temperature) or sampled_temperature <= 0:
                raise ValueError("sampling temperature must be positive")
        frame_weights = _probabilities(conformation["conditional_frame_probabilities"], len(descriptors), "conditional frame weights")
        frame_ids = conformation["frame_ids"]
        if len(frame_ids) != len(descriptors) or len(set(frame_ids)) != len(frame_ids):
            raise ValueError("frame identities and descriptor rows must match uniquely")
        signatures = np.asarray(conformation.get("hydrogen_bond_signatures", np.zeros((len(descriptors), 0))))
        quantum_regions = conformation.get("quantum_region_signatures", ["solute"] * len(descriptors))
        if len(quantum_regions) != len(descriptors) or not all(isinstance(q, str) and q for q in quantum_regions):
            raise ValueError("one explicit quantum-region identity per frame required")
        if scenario.endswith("water") and "quantum_region_signatures" not in conformation:
            raise ValueError("water MD must record first-shell quantum membership per frame")
        if signatures.ndim == 1:
            signatures = signatures[:, None]
        if signatures.ndim != 2 or len(signatures) != len(descriptors):
            raise ValueError("hydrogen-bond signatures must match frames")
        if np.issubdtype(signatures.dtype, np.number) and not np.all(np.isfinite(signatures)):
            raise ValueError("hydrogen-bond signatures must be finite")
        signatures = np.column_stack((signatures.astype(str), quantum_regions))
        result = cluster_phase_space(descriptors,
            partition_signatures=signatures,
            geometric_rms_threshold=float(request["clustering"]["rms_threshold"]),
            config=FastClusteringConfig(random_seed=int(request["clustering"]["seed"]), workers=1))
        for g, representative in enumerate(result.representative_frame_indices):
            members = np.flatnonzero(result.frame_labels == g)
            conditional = float(frame_weights[members].sum())
            if conditional == 0:
                raise ValueError("zero-probability group must be removed explicitly before reference acquisition")
            groups.append(dict(id=f"{conformation['id']}:g{g}", conformer_id=conformation["id"],
                conformer_probability=float(p_c), conditional_group_probability=conditional,
                probability=float(p_c) * conditional,
                representative_frame_id=frame_ids[int(representative)],
                environment_id=_fingerprint(dict(boundary=environment,
                    quantum_region=quantum_regions[int(representative)], conformer=conformation["id"])),
                frame_ids=[frame_ids[int(i)] for i in members],
                conditional_member_probabilities=(frame_weights[members] / conditional).tolist(),
                sampling=source))
    plan = dict(schema=PLAN_SCHEMA, protocol_id=PROTOCOL_ID, scenario=scenario,
                temperature_K=temperature, environment=environment, groups=groups,
                status="awaiting_anharmonic_references",
                sequence=["completed_sampling", "conditional_clustering", "anharmonic_references",
                          "weighted_reference_spectra", "within_group_pmm_fluctuations"],
                request_sha256=_fingerprint(request))
    plan["reference_requirements"] = [dict(group_id=group["id"],
        representative_frame_id=group["representative_frame_id"],
        environment_id=group["environment_id"],
        refinement_owner="LINK", environmental_reference="ONIOM with quantum first shell" if scenario.endswith("water") else "ellipsoidal continuum",
        nuclear_owner="TRINITY", nuclear_models=["gvpt2+dvr", "pdvci"],
        small_amplitude="GVPT2", large_amplitude_quantum=["Fourier", "DVR"],
        classical_motion="conditional sampled coordinates, disjoint from quantum coordinates",
        vibronic="same motion partition on each explicitly identified electronic surface",
        export_api="matrix_trinity.solution_pmm.reference_from_owner",
        status="awaiting_completed_owner_reference") for group in groups]
    plan["plan_sha256"] = _fingerprint(plan)
    return plan


def assemble_solution_spectroscopy(request):
    """Average anharmonic centroid spectra, then member-minus-centroid PMM spectra."""
    from matrix_trinity.solution_pmm import transition_lines, line_profile, validate_reference, complex_array

    plan = request["plan"]
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("unsupported solution spectroscopy plan")
    if plan.get("plan_sha256") != _fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ValueError("solution plan fingerprint changed")
    axis = np.asarray(request["axis_cm"], float)
    references = request["references"]
    if set(references) != {g["id"] for g in plan["groups"]}:
        raise ValueError("every sampled group needs exactly one anharmonic reference")
    channels = request["channels"]
    if not channels or len({c["name"] for c in channels}) != len(channels):
        raise ValueError("distinct observable channels required")
    profiles = {c["name"]: dict(reference=np.zeros(len(axis)), fluctuation=np.zeros(len(axis)),
                               units=c["units"]) for c in channels}
    diagnostics = []
    for group in plan["groups"]:
        record = references[group["id"]]
        reference = record["reference"]
        validate_reference(reference)
        if reference["geometry_id"] != group["representative_frame_id"]:
            raise ValueError("anharmonic reference is not the selected real representative")
        if record.get("plan_sha256") != plan["plan_sha256"]:
            raise ValueError("reference belongs to a different sampling/boundary plan")
        if reference["environment_id"] != group["environment_id"]:
            raise ValueError("reference quantum region or ellipsoidal environment changed")
        frames = record["perturbations"]
        if set(frames) != set(group["frame_ids"]):
            raise ValueError("every member requires an explicit PMM perturbation, including the representative")
        origin = frames[group["representative_frame_id"]]
        if np.any(np.abs(complex_array(origin["delta_hamiltonian_cm"])) > 1e-12) or any(
                np.any(np.abs(complex_array(v)) > 1e-12) for v in origin.get("delta_operators", {}).values()):
            raise ValueError("representative PMM correction must vanish; subtract its reference interaction")
        if "final_surface" in reference and np.any(np.abs(complex_array(origin["delta_final_hamiltonian_cm"])) > 1e-12):
            raise ValueError("final-surface representative PMM correction must vanish")
        for channel in channels:
            lines = transition_lines(reference, channel, temperature_K=plan["temperature_K"])
            baseline = line_profile(lines, axis, request["hwhm_cm"])
            fluctuation = np.zeros(len(axis))
            for frame_id, weight in zip(group["frame_ids"], group["conditional_member_probabilities"], strict=True):
                member = transition_lines(reference, channel, temperature_K=plan["temperature_K"],
                                          perturbation=frames[frame_id])
                fluctuation += weight * (line_profile(member, axis, request["hwhm_cm"]) - baseline)
            profiles[channel["name"]]["reference"] += group["probability"] * baseline
            profiles[channel["name"]]["fluctuation"] += group["probability"] * fluctuation
            diagnostics.append(dict(group_id=group["id"], channel=channel["name"], **lines["diagnostics"]))
    serial = {}
    for name, result in profiles.items():
        serial[name] = dict(units=result["units"]+" per (cm^-1)",
                            integrated_line_strength_units=result["units"], reference=result["reference"].tolist(),
                            fluctuation=result["fluctuation"].tolist(),
                            total=(result["reference"] + result["fluctuation"]).tolist())
    return dict(schema=RESULT_SCHEMA, protocol_id=PROTOCOL_ID, plan_sha256=plan["plan_sha256"],
                axis_cm=axis.tolist(), temperature_K=plan["temperature_K"], channels=serial,
                groups=plan["groups"], diagnostics=diagnostics,
                status="assembled_finite_model", scientific_accuracy_certified=False,
                approximation="fixed retained reference basis with explicit Hamiltonian/property PMM differences",
                source_sha256=_fingerprint(request))


def run_solution_spectroscopy(request):
    if request.get("stage") == "prepare":
        return prepare_solution_spectroscopy(request)
    if request.get("stage") == "assemble":
        return assemble_solution_spectroscopy(request)
    raise ValueError("select prepare or assemble")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    result = run_solution_spectroscopy(request)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
