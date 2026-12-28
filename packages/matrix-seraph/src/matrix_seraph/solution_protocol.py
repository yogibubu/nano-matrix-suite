"""Executable KEYMAKER solution-spectroscopy handoffs over existing owners.

No solvent parameters, electronic methods, MD settings or sampling weights are
invented here. Pure-solvent boundary calibration is spherical; molecular
insertion and production use the recorded ellipsoid and cavity.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

PROTOCOL_ID = "solution-anharmonic-ensemble-pmm.v1"
ENVIRONMENT_SCHEMA = "matrix.seraph.solution_environment.v1"


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_solution_solvents():
    from matrix_zaff.solvent_library import available_glob_solvents, glob_solvent_model
    result = []
    for name in available_glob_solvents():
        model = glob_solvent_model(name)
        molecular_model = model.record.get("force_field", {}).get("name", "resident GAFF2/CM5")
        if name == "spc_water": molecular_model = "SPC boundary recipe; explicit atomistic model must be selected"
        result.append(dict(name=name, molecular_model=molecular_model,
            boundary_available=not model.requires_adaptive_uvdw,
            pure_solvent_calibration_geometry="sphere",
            source=model.provenance, site_count=model.site_count,
            boundary_source=model.record.get("uvdw", {}).get("calibration_provenance")))
    result.append(dict(name="tip3p-fb", molecular_model="TIP3P-FB",
                       boundary_available=True, pure_solvent_calibration_geometry="sphere",
                       source={"doi": "10.1021/acs.jctc.2c00046"}, site_count=3))
    return dict(schema="matrix.seraph.solution_solvents.v1", solvents=result,
                caveat="Boundary availability is not validation of every molecular force field or observable.")


def prepare_solution_environment(request, directory):
    from matrix_oracle.api import analyze_structure
    from matrix_chem import read_geometry_with_kind, BOHR_TO_ANGSTROM
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_architect.solvated_ellipsoid import build_solvated_ellipsoid
    from matrix_mifune.cartesian import AMU_TO_ELECTRON_MASS

    root = Path(directory).resolve(); root.mkdir(parents=True, exist_ok=True)
    source = Path(request["solute"]).expanduser().resolve()
    request_hash = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
    record_path = root / "environment.json"
    if record_path.exists():
        saved = json.loads(record_path.read_text())
        if (saved.get("request_sha256") != request_hash or
                saved.get("solute_source_sha256") != _hash_file(source) or
                saved.get("initial_state_sha256") != _hash_file(saved["initial_state"])):
            raise ValueError("existing environment differs; preserve it and use another directory")
        return saved
    if (root / "solute.xyzin").exists() or (root / "initial.npz").exists():
        raise ValueError("incomplete existing environment must be inspected before replacement")
    perception = root / "solute.xyzin"
    # Existing ORACLE owns interpretation and population acquisition. The
    # caller explicitly selects its established options; no silent upgrade.
    oracle = analyze_structure(source, perception, **request["oracle_options"])
    geometry = read_geometry_with_kind(perception, "auto")
    solvent_name = request["solvent"]
    if solvent_name == "tip3p-fb":
        from matrix_zaff.tip3p_fb import tip3p_fb_parameters
        model = tip3p_fb_parameters()
        elements = ("O", "H", "H")
        coordinates = model.reference_geometry_bohr() * BOHR_TO_ANGSTROM
        solvent_masses = [model.oxygen_mass_dalton, model.hydrogen_mass_dalton, model.hydrogen_mass_dalton]
        provenance = model.provenance
    else:
        from matrix_zaff.solvent_library import glob_solvent_model
        model = glob_solvent_model(solvent_name)
        if model.requires_adaptive_uvdw:
            raise ValueError("solvent requires completed pure-sphere boundary calibration")
        elements = tuple(atomic_symbol(int(z)) for z in model.record["atomic_numbers"])
        coordinates = model.reference_coordinates_angstrom
        solvent_masses = model.masses_dalton
        provenance = model.provenance
    assembly = build_solvated_ellipsoid(geometry.atoms, geometry.coordinates_angstrom,
                                       elements, coordinates, **request["construction"])
    solute_masses = np.asarray(request["solute_masses_dalton"], float)
    if solute_masses.shape != (len(geometry.atoms),) or not np.all(np.isfinite(solute_masses)) or np.any(solute_masses <= 0):
        raise ValueError("explicit positive isotope masses required in the perceived atom order")
    xyz = np.vstack((assembly.solute_coordinates_angstrom, assembly.solvent_coordinates_angstrom.reshape(-1, 3)))
    masses = np.r_[solute_masses, np.tile(solvent_masses, assembly.retained_solvent_count)]
    initial = root / "initial.npz"
    mobile = np.ones(len(xyz), bool)
    if request["solute_policy"] == "fixed":
        mobile[:len(geometry.atoms)] = False
    elif request["solute_policy"] != "mobile":
        raise ValueError("select fixed or mobile solute explicitly")
    np.savez(initial, coordinates_bohr=xyz / BOHR_TO_ANGSTROM,
             masses_electron=masses * AMU_TO_ELECTRON_MASS, mobile_atoms=mobile)
    environment = dict(schema=ENVIRONMENT_SCHEMA, protocol_id=PROTOCOL_ID,
        request_sha256=request_hash,
        oracle=oracle.to_dict(), solute_source_sha256=_hash_file(source),
        initial_state=str(initial), initial_state_sha256=_hash_file(initial),
        solvent=solvent_name, solvent_provenance=provenance,
        solvent_model_role="construction template; MD field supplied separately and identified",
        assembly_sha256=assembly.sha256, solvent_count=assembly.retained_solvent_count,
        solute_atom_count=len(geometry.atoms), solvent_elements=list(elements),
        ellipsoid_semiaxes_angstrom=assembly.semiaxes_angstrom.tolist(),
        ellipsoid_center_angstrom=[0., 0., 0.], ellipsoid_orientation=np.eye(3).tolist(),
        canonical_rotation=assembly.canonical_rotation.tolist(),
        canonical_origin_angstrom=assembly.canonical_origin_angstrom.tolist(),
        pure_solvent_calibration_geometry="sphere", insertion="whole-molecule cavity carving",
        status="awaiting_frozen_md_field_and_equilibration")
    (root / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    return environment


def run_solution_dynamics(request, directory):
    from matrix_mifune.cli import _load_evaluator
    from matrix_mifune.workflow import run_configured_dynamics

    root = Path(directory).resolve(); root.mkdir(parents=True, exist_ok=True)
    environment_path = Path(request["environment_file"]).resolve()
    environment = json.loads(environment_path.read_text())
    if environment.get("schema") != ENVIRONMENT_SCHEMA:
        raise ValueError("MIFUNE requires the prepared solvent-cavity handoff")
    initial = Path(environment["initial_state"])
    if _hash_file(initial) != environment["initial_state_sha256"]:
        raise ValueError("initial solute/solvent assembly changed")
    field_path = Path(request["field_artifact"]).resolve()
    if _hash_file(field_path) != request["field_sha256"]:
        raise ValueError("ARCHITECT/ZAFF field changed after preparation")
    config = dict(request["config"])
    settings = dict(config.get("evaluator", {}))
    settings.update(initial_state=str(initial), environment_file=str(environment_path),
                    environment_sha256=_hash_file(environment_path), field_artifact=str(field_path),
                    field_sha256=request["field_sha256"])
    config["evaluator"] = settings
    frozen_config = {key: value for key, value in config.items() if key not in {"steps", "checkpoint_metadata"}}
    config["checkpoint_metadata"] = dict(user=config.get("checkpoint_metadata"),
        environment_sha256=settings["environment_sha256"], field_sha256=request["field_sha256"],
        frozen_config_sha256=hashlib.sha256(json.dumps(frozen_config, sort_keys=True).encode()).hexdigest())
    phase = request["phase"]
    if phase not in {"equilibration", "production"}:
        raise ValueError("declare equilibration or production")
    if request.get("initial_state"):
        initial = Path(request["initial_state"]).resolve()
        if _hash_file(initial) != request["initial_state_sha256"]:
            raise ValueError("equilibrated initial state changed")
    checkpoint = root / f"{phase}.checkpoint.json"
    resume = bool(request.get("resume", False))
    if checkpoint.exists() and not resume:
        raise ValueError("checkpoint exists; resume the established calculation")
    if phase == "production" and not checkpoint.exists():
        evidence_path = request.get("equilibration_evidence_file")
        if not evidence_path or _hash_file(evidence_path) != request.get("equilibration_evidence_sha256"):
            raise ValueError("production requires the completed equilibration evidence file and hash")
        evidence = json.loads(Path(evidence_path).read_text())
        if evidence.get("schema") == "matrix.seraph.solution_protocol_stage_result.v1":
            evidence = evidence["result"]
        if (evidence.get("phase") != "equilibration" or evidence.get("status") != "completed_declared_segment"
                or evidence.get("field_sha256") != request["field_sha256"]
                or evidence.get("environment_sha256") != settings["environment_sha256"]
                or _hash_file(evidence["checkpoint"]) != evidence["checkpoint_sha256"]
                or _hash_file(evidence["output"]) != evidence["trajectory_sha256"]):
            raise ValueError("equilibration state, field, boundary or trajectory changed")
        # Preserve momenta, bath/random streams and biases through the existing
        # restart owner; production does not restart from the carved lattice.
        shutil.copy2(evidence["checkpoint"], checkpoint)
        resume = True
    evaluator = _load_evaluator(request["evaluator_factory"], settings)
    result = run_configured_dynamics(initial, root / f"{phase}.npz", config,
        evaluator, checkpoint_path=checkpoint, resume=resume)
    return dict(schema="matrix.seraph.solution_dynamics.v1", protocol_id=PROTOCOL_ID,
                phase=phase, environment_sha256=_hash_file(environment_path),
                field_sha256=request["field_sha256"], output=str(result.output_path),
                checkpoint=str(result.checkpoint_path), completed_steps=result.completed_steps,
                checkpoint_sha256=_hash_file(result.checkpoint_path),
                sampled_frames=result.sampled_frames, trajectory_sha256=_hash_file(result.output_path),
                status="completed_declared_segment")


def describe_solution_trajectory(request):
    """Bridge the actual MIFUNE archive to CYPHER's solvent descriptors.

    HB signatures and quantum-shell atom maps are supplied by the declared
    chemistry/perception analysis, not guessed from an undocumented cutoff.
    """
    from matrix_chem import BOHR_TO_ANGSTROM
    from matrix_cypher.solvent import solute_solvent_distance_descriptors
    environment_path = Path(request["environment_file"]).resolve()
    environment = json.loads(environment_path.read_text())
    trajectory_path = Path(request["trajectory"]).resolve()
    if _hash_file(trajectory_path) != request["trajectory_sha256"]:
        raise ValueError("MD trajectory changed before descriptor analysis")
    with np.load(trajectory_path, allow_pickle=False) as archive:
        if str(archive["schema"].item()) != "matrix.mifune.trajectory.v1":
            raise ValueError("descriptor stage requires a MIFUNE trajectory")
        frames = np.asarray(archive["frames_bohr"], float) * BOHR_TO_ANGSTROM
        steps = np.asarray(archive["sample_steps"], int)
        bias = np.asarray(archive["bias_energy_hartree"], float)
    ns = int(environment["solute_atom_count"])
    nm = int(environment["solvent_count"])
    na = len(environment["solvent_elements"])
    if frames.shape != (len(steps), ns+nm*na, 3) or len(set(steps.tolist())) != len(steps):
        raise ValueError("MD frame identity or solute/solvent ordering differs from the prepared environment")
    if request.get("conditional_frame_probabilities") is not None:
        weights = request["conditional_frame_probabilities"]
    else:
        if not request.get("unbiased_equilibrium") or np.any(~np.isfinite(bias)) or np.any(abs(bias) > 1e-14):
            raise ValueError("biased or unequilibrated MD needs explicit reweighted conditional probabilities")
        weights = (np.ones(len(frames))/len(frames)).tolist()
    descriptors = solute_solvent_distance_descriptors(frames[:, :ns],
        frames[:, ns:].reshape(len(frames), nm, na, 3), **request["descriptor_policy"])
    return dict(id=request["conformer_id"], probability=request["conformer_probability"],
        descriptors=descriptors.tolist(), frame_ids=[request["conformer_id"]+":step"+str(s) for s in steps],
        conditional_frame_probabilities=weights,
        hydrogen_bond_signatures=request["hydrogen_bond_signatures"],
        quantum_region_signatures=request["quantum_region_signatures"],
        sampling=dict(sampler="MD", source_sha256=request["trajectory_sha256"],
                      environment_sha256=_hash_file(environment_path),
                      temperature_K=request["sampling_temperature_K"]),
        status="descriptors_ready_for_conditional_clustering")


def run_solution_protocol(request, *, directory=None):
    if not isinstance(request, dict) or request.get("schema") != "matrix.seraph.solution_protocol_request.v1":
        raise ValueError("unsupported KEYMAKER solution protocol request")
    stage = request.get("stage")
    payload = request.get("payload", {})
    if stage == "solvents":
        result = available_solution_solvents()
    elif stage == "environment":
        if directory is None: raise ValueError("environment stage needs an output directory")
        result = prepare_solution_environment(payload, directory)
    elif stage == "dynamics":
        if directory is None: raise ValueError("dynamics stage needs an output directory")
        result = run_solution_dynamics(payload, directory)
    elif stage == "describe":
        result = describe_solution_trajectory(payload)
    elif stage in {"prepare", "assemble"}:
        from matrix_cypher.solution_spectroscopy import run_solution_spectroscopy
        if payload.get("stage") != stage:
            raise ValueError("KEYMAKER and owner stage differ")
        result = run_solution_spectroscopy(payload)
    else:
        raise ValueError("unknown solution protocol stage")
    return dict(schema="matrix.seraph.solution_protocol_stage_result.v1", protocol_id=PROTOCOL_ID,
                stage=stage, status=result.get("status", "completed"), result=result)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    result = run_solution_protocol(request, directory=args.directory)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
