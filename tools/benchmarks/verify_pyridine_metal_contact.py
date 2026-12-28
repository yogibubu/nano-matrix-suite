"""Full quantum pyridine--Ag20/Au20 Raman response at a frozen geometry.

Only the authorized four molecular modes and one displacement magnitude are
used. Metal atoms stay fixed. No external field of those same atoms is applied.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

BOHR = 0.529177210903


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def prepare(folder):
    from matrix_chem import MolecularGeometry
    from matrix_chem.symmetry import (
        analyze_molecular_symmetry,
        cartesian_operation_matrix,
    )

    reference = json.loads((folder / "reference.json").read_text())
    for metal in ("Ag", "Au"):
        with np.load(folder / metal / "fields.npz") as data:
            xyz = np.vstack((data["molecule_bohr"], data["metal_bohr"])) * BOHR
            rotation = data["rotation"]
        symbols = reference["symbols"] + [metal] * 20
        geometry = MolecularGeometry(tuple(symbols), xyz, charge=0, multiplicity=1)
        symmetry = analyze_molecular_symmetry(
            geometry,
            distance_tolerance=1e-6,
            inertia_tolerance=1e-6,
            max_rotation_order=6,
        )
        operations = [
            cartesian_operation_matrix(op.rotation, np.array(op.permutation) - 1)
            for op in symmetry.operations
        ]
        directory = folder / "complex" / metal
        directory.mkdir(parents=True, exist_ok=True)
        control = []
        for i, band in enumerate(reference["wilson"]):
            displacement = np.zeros_like(xyz)
            displacement[:11] = np.asarray(reference["modes"])[i] @ rotation.T
            eligible = [
                op.label
                for op, matrix in zip(symmetry.operations, operations, strict=True)
                if np.max(abs(matrix @ displacement.ravel() + displacement.ravel()))
                < 1e-9
            ]
            control.append(dict(band=band, negative_equivalent_operations=eligible))
            if eligible:
                raise RuntimeError(
                    "An equivalent negative point must be transformed before acquisition"
                )
            for side, sign in (("minus", -1), ("plus", 1)):
                point = directory / f"{band}-{side}"
                point.mkdir(exist_ok=True)
                write(
                    point / "geometry.json",
                    dict(
                        symbols=symbols,
                        coordinates_angstrom=(
                            xyz
                            + sign * reference["step_angstrom_sqrt_amu"] * displacement
                        ).tolist(),
                        molecular_mode=reference["mode_ids"][i],
                        band=band,
                        shift_cm=reference["frequencies_cm"][i],
                        metal=metal,
                        frozen_metal_atoms=list(range(11, 31)),
                        electronic_contact=True,
                        extra_metal_field=False,
                    ),
                )
        write(
            directory / "displacement-qualification.json",
            dict(
                point_group=symmetry.point_group,
                geometry_max_deviation_angstrom=symmetry.max_deviation,
                modes=control,
                electronic_points=8,
                displacement_magnitudes=[reference["step_angstrom_sqrt_amu"]],
                normal_reference=reference["normal_reference_sha256"],
                metal_atoms_frozen=True,
            ),
        )
        print(metal, "DISPLACEMENTS_QUALIFIED", symmetry.point_group, flush=True)


def checked_restart_action(apply, vectors, products, directory):
    """Qualify the first native action against preserved Ritz products."""
    checked = False

    def guarded(trials):
        nonlocal checked
        actual = np.asarray(apply(trials))
        if not checked:
            mixing = np.asarray(trials) @ vectors.T
            span_error = float(np.linalg.norm(trials - mixing @ vectors))
            expected = mixing @ products
            error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
            passed = span_error < 1e-9 and error < 1e-9
            write(directory / "resumed-operator-check.json", dict(
                native_operator_relative_error=error,
                preserved_subspace_error=span_error, passed=passed,
            ))
            if not passed:
                raise RuntimeError("The resumed native operator differs from the saved Ritz reference")
            checked = True
        return actual

    return guarded


def scf_array_fingerprints(values):
    return {
        k: hashlib.sha256(np.ascontiguousarray(values[k]).tobytes()).hexdigest()
        for k in ("mo_coeff", "mo_occ", "mo_energy", "e_tot")
    }


def cached_preconditioner_vectors(folder, directory, saved, scf_loader):
    """Reuse actual Ritz vectors tied to the already qualified SCF record."""
    energies = np.asarray(saved["energies_hartree"])
    if saved.get("source_snapshot"):
        snapshot = (folder / saved["source_snapshot"]).resolve()
        if not snapshot.is_relative_to(directory.resolve()):
            raise ValueError("The Ritz snapshot is outside its electronic point")
        status = json.loads((snapshot / "tda-ritz-checkpoint.json").read_text())
        if status["scf_array_sha256"] != saved["signature"]["scf_array_sha256"]:
            raise ValueError("The Ritz vectors belong to different SCF orbitals")
        with np.load(snapshot / "tda-ritz-checkpoint.npz") as data:
            if not np.allclose(data["energies"], energies, atol=1e-12, rtol=0):
                raise ValueError("The Ritz vectors and energies differ")
            return np.array(data["vectors"].T, copy=True)
    # Native TDA uses 2 X^H X = 1. Restore unit-normalized Ritz columns.
    data = scf_loader(str(directory / "scf.chk"), "tddft")
    if data is None or "e" not in data or "xy" not in data:
        return None  # Preserve the diagonal fallback rather than invent vectors.
    if not np.allclose(data["e"], energies, atol=1e-12, rtol=0):
        raise ValueError("The native TDA checkpoint has different eigenvalues")
    if any(np.any(np.asarray(y) != 0) for _, y in data["xy"]):
        raise ValueError("Expected native TDA vectors with zero Y component")
    return np.stack([np.asarray(x).ravel() * np.sqrt(2) for x, _ in data["xy"]], axis=1)


def response_restart_vectors(directory, reference, fingerprints):
    restart = directory / "response-restart"
    if not restart.exists():
        return None
    path = restart / "initial-vectors.npz"
    status = json.loads((restart / "initial-vectors.json").read_text())
    if (status['schema'] != 'matrix.pyscf.response_initial_vectors.v1'
            or not status['initial_guess_only'] or status['accepted_response']
            or status['scf_array_sha256'] != fingerprints
            or status['geometry_sha256'] != hashlib.sha256((directory/'geometry.json').read_bytes()).hexdigest()
            or status['laser_nm'] != reference['laser_nm']
            or status['damping_hartree'] != reference['damping_hartree']
            or status['initial_vectors_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('The response restart belongs to another reference or optical condition')
    with np.load(path, allow_pickle=False) as data:
        return np.array(data['vectors'], copy=True)


def response_restart_pairs(directory, apply, additional_pairs=None):
    """Qualify restored Arnoldi images before they affect preconditioning."""
    restart=directory/'response-restart'
    path=restart/'operator-pairs.npz'
    if path.exists():
        status=json.loads((restart/'initial-vectors.json').read_text())
        if (not status.get('operator_pairs_require_action_check')
                or status['operator_pairs_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError('Unqualified or changed Arnoldi operator pairs')
        with np.load(path,allow_pickle=False) as data:
            vectors,products=np.array(data['vectors']),np.array(data['products'])
    elif additional_pairs is None:
        return None,None
    else:
        vectors,products=np.asarray(additional_pairs[0]),np.asarray(additional_pairs[1])
        additional_pairs=None
    if additional_pairs is not None:
        vectors=np.vstack((vectors,additional_pairs[0]))
        products=np.vstack((products,additional_pairs[1]))
    if (vectors.ndim!=2 or vectors.shape!=products.shape or not len(vectors)
            or not np.isfinite(vectors).all() or not np.isfinite(products).all()):
        raise ValueError('Invalid restored Arnoldi operator pairs')
    weights=np.random.default_rng(413).normal(size=len(vectors))
    vector=weights@vectors;expected=weights@products
    actual=apply(vector)
    error=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(actual),1e-30))
    write(directory/'restored-krylov-action-check.json',dict(relative_error=error,
        passed=error<1e-10,restored_columns=len(vectors),original_space=True))
    if not np.isfinite(error) or error>=1e-10:
        raise RuntimeError('The restored Arnoldi images differ from the original electronic action')
    return vectors,products


def qualified_component_checkpoint(directory,mf,signature,reference,previous_start):
    """Import already native-checked components of this same frozen problem."""
    path=directory/'response-components.json'
    if not path.exists():return None,None
    from matrix_pyscf.damped_response import QualifiedResponseComponents
    from matrix_pyscf.tda_operator import _reference_signature
    status=json.loads(path.read_text());archive=directory/'response-components.npz'
    current_hashes=scf_array_fingerprints(mf.__dict__)
    saved_model=status.get('electronic_model',previous_start.get('electronic_model'))
    if (status['schema']!='matrix.pyscf.qualified_response_components.v1'
            or status['scf_array_sha256']!=current_hashes
            or previous_start.get('scf_array_sha256')!=current_hashes
            or saved_model!=signature or previous_start.get('response_tolerance')!=1e-9
            or status['laser_nm']!=reference['laser_nm']
            or status['damping_hartree']!=reference['damping_hartree']
            or status['archive_sha256']!=hashlib.sha256(archive.read_bytes()).hexdigest()
            or status.get('reference_signature',_reference_signature(mf))!=_reference_signature(mf)):
        raise ValueError('Qualified components belong to another frozen electronic/optical problem')
    with np.load(archive,allow_pickle=False) as data:
        vectors=np.array(data['response_vectors'])
        pairs=(np.array(data['recycle_vectors']),np.array(data['recycle_products']))
    certificate=QualifiedResponseComponents(_reference_signature(mf),(0.,0.,0.),
        reference['laser_nm'],reference['damping_hartree'],vectors,tuple(status['diagnostics']))
    return certificate,pairs


def point(folder, metal, band, side):
    from pyscf import dft, gto, lib, scf, tdscf
    from matrix_pyscf.tda_operator import native_tda_roots, tda_stability_check, prepare_tda_operator, _reference_signature
    from pyscf.gto.basis import parse_gaussian
    from matrix_trinity.pyscf_iterative_response import PySCFIterativePolarizability

    threads = int(os.environ.get("OMP_NUM_THREADS", "24"))
    if threads < 1:
        raise ValueError("OMP_NUM_THREADS must be a positive integer")
    lib.num_threads(threads)
    directory = folder / "complex" / metal / f"{band}-{side}"
    if (directory / "response.json").exists():
        print("Reusing completed response", directory, flush=True)
        return
    reference = json.loads((folder / "reference.json").read_text())
    geometry = json.loads((directory / "geometry.json").read_text())
    ritz_path = directory / "tda-ritz-checkpoint.npz"
    scf_status_path = directory / "scf-qualified.json"
    resume = ritz_path.exists() or scf_status_path.exists()
    basis = {metal: "def2-svp"}
    for block in (folder / "jun-cc-pVTZ.gbs").read_text().split("****"):
        if block.strip():
            lines = block.strip().splitlines()
            basis[lines[0].split()[0]] = parse_gaussian.parse("\n".join(lines[1:]))
    mol = gto.M(
        atom=list(
            zip(geometry["symbols"], geometry["coordinates_angstrom"], strict=True)
        ),
        unit="Angstrom",
        basis=basis,
        ecp={metal: "def2-svp"},
        spin=0,
        charge=0,
        cart=False,
        max_memory=60000,
        verbose=4,
        output=str(directory / ("continuation.log" if resume else "electronic.log")),
    )
    mf = dft.RKS(mol).density_fit()
    mf.xc = "CAM-B3LYP"
    mf.grids.level = 4
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-10
    mf.max_cycle = 150
    mf.diis_space = 16
    mf.chkfile = str(directory / "scf.chk")
    checkpoint = Path(mf.chkfile)
    if not checkpoint.exists():
        checkpoint = folder / "complex" / metal / "reference/scf.chk"
    if not checkpoint.exists():
        raise RuntimeError(
            "Wait for the converged parent checkpoint before the displaced SCF"
        )
    started = time.monotonic()
    signature = dict(
        geometry_sha256=hashlib.sha256((directory / "geometry.json").read_bytes()).hexdigest(),
        molecular_basis_sha256=hashlib.sha256((folder / "jun-cc-pVTZ.gbs").read_bytes()).hexdigest(),
        xc=mf.xc, metal_basis="def2-svp", metal_ecp="def2-svp",
        density_fitting=True, grid_level=4, small_rho_cutoff=0,
    )
    seed_status = None
    if ritz_path.exists():
        seed_status = json.loads((directory / "tda-ritz-checkpoint.json").read_text())
    if resume:
        values = scf.chkfile.load(mf.chkfile, "scf")
        original_mol = scf.chkfile.load_mol(mf.chkfile)
        if (original_mol.ao_labels() != mol.ao_labels()
                or np.max(abs(original_mol.atom_coords() - mol.atom_coords())) > 1e-12):
            raise RuntimeError("The stored SCF has a different molecular frame or AO order")
        expected = seed_status if seed_status is not None else json.loads(scf_status_path.read_text())
        if scf_array_fingerprints(values) != expected["scf_array_sha256"]:
            raise RuntimeError("The preserved SCF orbitals or energies have changed")
        if scf_status_path.exists() and json.loads(scf_status_path.read_text())["signature"] != signature:
            raise RuntimeError("The preserved SCF belongs to a different electronic model")
        mf.__dict__.update(values)
        mf.converged = True
        # The original acquisition explicitly disabled density pruning.
        mf.grids.build(with_non0tab=True)
        print(metal, band, side, "SCF_REUSED_ZERO_CYCLES", mf.e_tot, flush=True)
    else:
        density = mf.from_chk(str(checkpoint), project=True)
        mf.kernel(dm0=density)
        if not mf.converged:
            raise RuntimeError("Displaced complex SCF did not converge; checkpoint retained")
        print(metal, band, side, "SCF_COMPLETE", mf.e_tot, flush=True)
    write(scf_status_path, dict(
        signature=signature, converged=True, scf_array_sha256=scf_array_fingerprints(mf.__dict__),
    ))
    td = tdscf.TDA(mf)
    prepared_operator = None
    if os.environ.get('MATRIX_PYSCF_DF_RESPONSE_CACHE', '').lower() in ('1', 'true', 'yes'):
        prepared_operator = prepare_tda_operator(mf, df_exchange_cache=folder/'df-exchange-cache')
        prepared_apply, prepared_diagonal, _, _ = prepared_operator.for_reference(mf)
        td.gen_vind = lambda mean_field: (prepared_apply.batch, prepared_diagonal)
    td.nstates = 3
    # Native TDA otherwise discards negative eigenvalues during root selection.
    # Retain them: a stability check must not select positive roots by definition.
    td.positive_eig_threshold = -np.inf
    td.conv_tol = 1e-3  # Auxiliary sign diagnostic; not the Raman response tolerance.
    td.max_cycle = 100
    td.verbose = 5  # Native residual/iteration summaries for continuation diagnostics.
    seed = None
    if ritz_path.exists():
        with np.load(ritz_path) as data:
            seed, products = data["vectors"], data["products"]
        if (seed.shape != products.shape or seed.shape[0] != td.nstates
                or np.max(abs(seed @ seed.T - np.eye(td.nstates))) > 1e-8):
            raise RuntimeError("Invalid preserved Ritz subspace")
        native_factory = td.gen_vind

        def factory(mean_field):
            apply, diagonal = native_factory(mean_field)
            return checked_restart_action(apply, seed, products, directory), diagonal

        td.gen_vind = factory
        print(metal, band, side, "NATIVE_RITZ_CONTINUATION", seed.shape, flush=True)
    root_status_path = directory / "tda-qualified.json"
    reused_roots = root_status_path.exists()
    previous_auxiliary_seconds = 0.
    preconditioner_vectors = None
    root_signature = dict(
        scf_array_sha256=scf_array_fingerprints(mf.__dict__),
        electronic_model=signature, tolerance=td.conv_tol, nstates=td.nstates,
        negative_root_filter=False, trial_block_size=3,
    )
    if reused_roots:
        saved = json.loads(root_status_path.read_text())
        previous_auxiliary_seconds = saved.get("previous_auxiliary_stage_seconds", 0.)
        old_signature = dict(saved["signature"])
        wanted_signature = dict(root_signature)
        old_tolerance = old_signature.pop("tolerance")
        wanted_tolerance = wanted_signature.pop("tolerance")
        if old_signature != wanted_signature or old_tolerance > wanted_tolerance:
            raise RuntimeError("Stored TDA roots have a different reference or looser qualification")
        energies = np.asarray(saved["energies_hartree"])
        residual_bounds = np.asarray(saved.get("residual_bounds_hartree",
                                               np.full(len(energies), old_tolerance)))
        stability = tda_stability_check(energies, residual_bounds)
        if not stability["passed"]:
            raise RuntimeError("The cached root signs are not resolved by their residual bounds")
        preconditioner_vectors = cached_preconditioner_vectors(
            folder, directory, saved, scf.chkfile.load)
        print(metal, band, side, "QUALIFIED_TDA_ROOTS_REUSED", flush=True)
    else:
        # The checked roots diagnose stability only. The Raman solution below
        # uses the complete native operator, not these eigenpairs.
        for refinement in range(4):
            energies, vectors = native_tda_roots(td, initial_vectors=seed)
            if not np.all(td.converged) or not np.isfinite(energies).all() or min(energies) <= 0:
                raise RuntimeError("Lowest singlet TDA roots did not qualify; no shifting or deletion")
            residual_bounds = np.full(len(energies), td.conv_tol)
            stability = tda_stability_check(energies, residual_bounds)
            if stability["passed"]:
                break
            # A near-zero positive root needs a tighter diagnostic. Reuse its
            # computed Ritz vectors and integral caches, without another SCF.
            seed = np.asarray([np.asarray(x).ravel() * np.sqrt(2) for x, _ in vectors])
            td.conv_tol = min(td.conv_tol / 10, float(min(energies)) / 20)
        else:
            raise RuntimeError("The signs of the targeted TDA roots remain ambiguous")
        preconditioner_vectors = np.stack(
            [np.asarray(x).ravel() * np.sqrt(2) for x, _ in vectors], axis=1)
        write(root_status_path, dict(
            signature=root_signature, energies_hartree=np.asarray(energies).tolist(),
            residual_bounds_hartree=residual_bounds.tolist(),
            residual_bound_source="native convergence tolerance",
            native_tolerance_used=td.conv_tol, stability_check=stability,
            converged=True, stability_only=True, native_kernel_completed=True,
        ))
    previous_start_path=directory/'response-started.json'
    previous_start=json.loads(previous_start_path.read_text()) if previous_start_path.exists() else {}
    write(directory / "response-started.json", dict(
        scf_array_sha256=scf_array_fingerprints(mf.__dict__),
        electronic_model=signature, root_stability=stability,
        response_tolerance=1e-9, reused_scf=resume,
        preconditioner_ritz_rank=0 if preconditioner_vectors is None else len(energies),
        openmp_threads=threads,
        response_preconditioner=os.environ.get('MATRIX_PYSCF_RECYCLE_PRECONDITIONER','bfgs'),
    ))
    initial_response=response_restart_vectors(directory,reference,scf_array_fingerprints(mf.__dict__))
    recycle_space=int(os.environ.get('MATRIX_PYSCF_RECYCLE_SPACE','0'))
    initial_pairs=(None,None)
    qualified_components=None
    if recycle_space:
        if prepared_operator is None:raise ValueError('Prepare the original operator for recycled response')
        qualified_components,saved_pairs=qualified_component_checkpoint(
            directory,mf,signature,reference,previous_start)
        initial_pairs=response_restart_pairs(directory,prepared_operator.for_reference(mf)[0],saved_pairs)
    def save_component(component):
        target=directory/'response-components.npz'
        temporary=target.with_suffix('.tmp.npz')
        np.savez(temporary,response_vectors=component['response_vectors'],
                 recycle_vectors=component['recycle_vectors'],
                 recycle_products=component['recycle_products'])
        temporary.replace(target)
        write(directory/'response-components.json',dict(
            schema='matrix.pyscf.qualified_response_components.v1',
            scf_array_sha256=scf_array_fingerprints(mf.__dict__),
            electronic_model=signature,
            reference_signature=_reference_signature(mf),
            branch_index=component['branch_index'],axis=component['axis'],
            diagnostics=component['diagnostics'],
            archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            laser_nm=reference['laser_nm'],damping_hartree=reference['damping_hartree']))
        print(metal,band,side,'NATIVE_CHECKED_RESPONSE_COMPONENT',
              component['branch_index'],component['axis'],flush=True)
    provider = PySCFIterativePolarizability(
        mf, tolerance=1e-9,
        ritz_energies=None if preconditioner_vectors is None else energies,
        ritz_vectors=preconditioner_vectors,
        prepared_operator=prepared_operator,
        initial_response_vectors=initial_response,recycle_space=recycle_space,
        initial_krylov_vectors=initial_pairs[0],initial_krylov_products=initial_pairs[1],
        component_callback=save_component if recycle_space else None,
        qualified_components=qualified_components,
        recycle_preconditioner=os.environ.get('MATRIX_PYSCF_RECYCLE_PRECONDITIONER','bfgs'),
    )
    print(metal, band, side, "FULL_RESPONSE_PRECONDITIONER",
          provider.metadata["preconditioner"], provider.metadata["preconditioner_ritz_rank"], flush=True)
    record = provider.record(
        laser_nm=reference["laser_nm"], damping_hartree=reference["damping_hartree"]
    )
    record.update(
        energy_hartree=float(mf.e_tot),
        minimum_checked_tda_root_ev=float(min(energies) * 27.211386245988),
        checked_roots=len(energies),
        tda_trial_block_size=3,
        tda_stability=stability,
        resumed_scf=resume,
        reused_qualified_tda_roots=reused_roots,
        resumed_ritz_vectors=0 if seed is None else len(seed),
        negative_root_filter=False,
        openmp_threads=threads,
        electronic_contact=True,
        extra_metal_field=False,
        host=platform.node(),
        elapsed_seconds=time.monotonic() - started,
        previous_stage_seconds=(previous_auxiliary_seconds +
            (0 if seed_status is None else seed_status.get("previous_stage_seconds", 0))),
    )
    write(directory / "response.json", record)
    print(
        metal,
        band,
        side,
        "CONTACT_RAMAN_COMPLETE",
        record["elapsed_seconds"],
        flush=True,
    )


def assemble(folder):
    """Use the existing TRINITY interchange and intensity owners, with no metal field twice."""
    from matrix_trinity.pyscf_response import link_raman_displacements
    from matrix_link.sers_response import read_link_raman_response
    from matrix_trinity.sers import sers_stokes_lines

    reference = json.loads((folder / "reference.json").read_text())
    rows = []
    controls = []
    for metal in ("Ag", "Au"):
        modes = []
        for k, band in enumerate(reference["wilson"]):
            sides = {}
            for side in ("minus", "plus"):
                path = folder / "complex" / metal / f"{band}-{side}" / "response.json"
                record = json.loads(path.read_text())
                if not record["electronic_contact"] or record["extra_metal_field"]:
                    raise ValueError(f"Inconsistent electronic partition: {path}")
                residual = (
                    max(r["relative_residual"] for r in record["response_diagnostics"])
                    if "response_diagnostics" in record
                    else record["response_relative_residual"]
                )
                if residual > 1e-9:
                    raise ValueError(f"Unqualified response residual: {path}")
                sides[side] = record
            modes.append(dict(
                mode=reference["mode_ids"][k],
                shift_cm=reference["frequencies_cm"][k],
                step_angstrom_sqrt_amu=reference["step_angstrom_sqrt_amu"],
                **sides,
            ))
        payload = link_raman_displacements(
            modes, laser_nm=reference["laser_nm"],
            damping_hartree=reference["damping_hartree"],
        )
        path = folder / "complex" / metal / "raman-displacements.json"
        write(path, payload)
        identifiers, shifts, tensors, _, _ = read_link_raman_response(path)
        if identifiers != reference["mode_ids"]:
            raise ValueError("Complex Raman mode order changed")
        # These tensors are already in the metal Cartesian frame.
        with np.load(folder / metal / "fields.npz") as data:
            rotation = data["rotation"]
        # Independently check the tensor interchange and intensity prefactors.
        direct_tensors = []
        reciprocity_errors = []
        minimum_absorptive_eigenvalues = []
        for band in reference["wilson"]:
            samples = []
            for side in ("minus", "plus"):
                point_path = folder / "complex" / metal / f"{band}-{side}"
                item = json.loads((point_path / "response.json").read_text())
                parts = np.asarray(item["tensor_au"])
                tensor = parts[..., 0] + 1j * parts[..., 1]
                reciprocity_errors.append(float(
                    np.linalg.norm(tensor - tensor.T) / np.linalg.norm(tensor)))
                absorptive = (tensor.imag + tensor.imag.T) / 2
                eigenvalues = np.linalg.eigvalsh(absorptive)
                minimum_absorptive_eigenvalues.append(float(eigenvalues[0]))
                if eigenvalues[0] < -1e-7 * max(1., np.linalg.norm(absorptive)):
                    raise ValueError("The sampled polarizability is not passive")
                samples.append(tensor)
            direct_tensors.append((samples[1] - samples[0]) * BOHR**3
                                  / (2 * reference["step_angstrom_sqrt_amu"]))
        direct_tensors = np.asarray(direct_tensors)
        interchange_error = float(np.linalg.norm(direct_tensors - tensors)
                                  / np.linalg.norm(direct_tensors))
        if interchange_error > 1e-12 or max(reciprocity_errors) > 1e-7:
            raise ValueError("Unqualified complex tensor interchange or reciprocity")
        if np.max(abs(rotation.T @ rotation - np.eye(3))) > 1e-10:
            raise ValueError("The supplied molecular frame is not orthonormal")
        values, real = [], []
        for incident in rotation.T:
            for detected in rotation.T:
                lines = sers_stokes_lines(
                    shifts, np.asarray(tensors), laser_nm=reference["laser_nm"],
                    excitation=incident,
                    reciprocal=np.broadcast_to(detected, (len(shifts), 3)),
                    temperature_k=298.0,
                )
                values.append(lines.complex_tensor)
                real.append(lines.real_only)
        values, real = np.asarray(values), np.asarray(real)
        # Independent Cartesian contraction; no SERS exporter or intensity owner.
        wavenumbers = np.asarray(shifts)
        laser_wavenumber = 1e7 / reference["laser_nm"]
        from matrix_trinity.sers import HC_OVER_KB_CM_K
        weight = ((1 - wavenumbers / laser_wavenumber)**4 / wavenumbers
                  / (-np.expm1(-HC_OVER_KB_CM_K * wavenumbers / 298.0)))
        normal = rotation[:, 2]
        direct_normal = weight * abs(np.einsum(
            "i,nij,j->n", normal, direct_tensors, normal))**2
        direct_mean = weight * np.sum(abs(direct_tensors)**2, axis=(1, 2)) / 9
        intensity_error = float(max(
            np.linalg.norm(values[8] - direct_normal) / np.linalg.norm(direct_normal),
            np.linalg.norm(values.mean(axis=0) - direct_mean) / np.linalg.norm(direct_mean)))
        if intensity_error > 1e-12 or not np.isfinite(values).all():
            raise ValueError("The independently evaluated line areas do not agree")
        controls.append(dict(metal=metal, passed=True,
            tensor_interchange_relative_error=interchange_error,
            maximum_polarizability_reciprocity_error=max(reciprocity_errors),
            line_area_relative_error=intensity_error,
            minimum_absorptive_eigenvalue_au=min(minimum_absorptive_eigenvalues)))
        for channel, areas, real_areas in (
            ("normal-normal", values[8], real[8]),
            ("nine-channel mean", values.mean(axis=0), real.mean(axis=0)),
        ):
            if not np.isfinite(areas).all() or areas[0] <= 0:
                raise ValueError("Invalid common-scale contact areas")
            for band, frequency, area, real_area in zip(
                reference["wilson"], shifts, areas, real_areas, strict=True,
            ):
                rows.append(dict(
                    metal=metal, model="Full quantum molecule-metal", channel=channel,
                    band=band, frequency_cm=float(frequency), area=float(area),
                    relative=float(100 * area / areas[0]),
                    area_real_tensor=float(real_area),
                    relative_real_tensor=float(100 * real_area / real_areas[0]),
                ))
    write(folder / "contact-sers-comparison.json", dict(
        scope="Frozen pyridine plus twenty explicit quantum metal atoms; no external field of those same atoms",
        electronic_contact=True, extra_metal_field=False,
        molecule_modes="Fixed isolated CAM-B3LYP reference; all metal atoms fixed",
        area_units="common Raman scale: angstrom^4 cm / amu; universal cross-section factor omitted",
        rows=rows, intensity_controls=controls,
    ))
    print("CONTACT_SERS_COMPLETE", len(rows), flush=True)


def main():
    if platform.node() not in {"oracle.sns.it", "neo.sns.it"}:
        raise RuntimeError("Electronic work requires an authorized remote host")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "point", "assemble"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--metal", choices=("Ag", "Au"))
    parser.add_argument("--band", choices=("1", "12", "9a", "8a"))
    parser.add_argument("--side", choices=("minus", "plus"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.folder)
    elif args.action == "assemble":
        assemble(args.folder)
    else:
        point(args.folder, args.metal, args.band, args.side)


if __name__ == "__main__":
    main()
