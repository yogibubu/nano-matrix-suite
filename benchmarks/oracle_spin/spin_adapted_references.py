"""Independent zero-T spin-adapted PBE0 validation of a frozen Fe profile.

ROKS is used uniformly for open-shell validation states, RKS for singlets.
No UKS energy is silently relabeled as a spin-adapted reference. All old
checkpoints remain seeds only. The frozen training parameters are not refit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]
sys.path.insert(0, str(Path(__file__).parent))
from calibration_panel import iron_calibration_panel
from pbe0_references import atomic_json


def restricted_orbital_stability(mf, *, maximum_iterations=100, progress_callback=None,
                                 subspace_dimension=1024, metric="kinetic", nroots=1,
                                 krylov_checkpoint=None, positive_preconditioner_floor=None):
    """Actual common-orbital energy Hessian, including open-shell rotations.

    Congruence with a positive diagonal metric preserves inertia. A signed
    eigenpair is certified with its residual. Modes can only rotate common
    orbitals, so instability following preserves the spin-adapted determinant.
    """
    from scipy.linalg import expm
    from pyscf import lib
    from pyscf.soscf.newton_ah import gen_g_hop_rohf, gen_g_hop_rhf
    from hessian_subspace import HessianSubspace
    import inspect
    import pyscf

    open_shell = mf.mol.spin != 0
    generator = gen_g_hop_rohf if open_shell else gen_g_hop_rhf
    gradient, hop, diagonal = generator(mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False)
    # PySCF's Newton equations use half the energy gradient/Hessian in these
    # rotation coordinates. Restore the energy derivative convention, checked
    # independently against actual paired orbital-rotation energies.
    gradient = 2 * gradient
    if metric not in {"kinetic", "physical"}:
        raise ValueError("unsupported orbital stability metric")
    scale = (np.ones_like(diagonal) if metric == "physical" else
             1.0 / np.sqrt(np.maximum(2 * abs(diagonal), 1.0e-3)))
    residual_tolerance = 1e-8 if metric == "physical" else 1e-7

    actions = 0
    operator_key = sha256(json.dumps(dict(
        schema="pyscf.common-orbital-energy-hessian.v1",
        version=pyscf.__version__, xc=mf.xc, grid_level=mf.grids.level,
        basis=mf.mol._basis, coordinates=mf.mol.atom_coords().tolist(),
        charge=mf.mol.charge, spin=mf.mol.spin,
        auxiliary_basis=str(mf.with_df.auxbasis), metric=metric,
        generator_sha256=sha256(inspect.getsource(generator).encode()).hexdigest(),
    ), sort_keys=True).encode()+np.asarray(mf.mo_coeff).tobytes()+np.asarray(mf.mo_occ).tobytes()+scale.tobytes()).hexdigest()
    saved = HessianSubspace(krylov_checkpoint, operator_key)

    def fresh_action(vector):
        nonlocal actions
        actions += 1
        return 2 * scale * np.asarray(hop(scale * vector)).real

    def action(vector):
        cached = saved.lookup(vector)
        return fresh_action(vector) if cached is None else cached

    n = len(gradient)
    if n == 0:
        return dict(status="stable", dimension=0, orbital_gradient_norm=0.0), None
    if n == 1:
        vector = np.ones(1)
        eigenvalue = float(action(vector)[0])
    else:
        diagonal_metric = 2 * diagonal * scale**2

        def precondition(residual, eigenvalue, vector):
            denominator = diagonal_metric-eigenvalue
            if positive_preconditioner_floor is not None:
                # Avoid amplifying individual rotations whose diagonal gap
                # happens to coincide with the current Ritz value.
                return residual / np.hypot(denominator, positive_preconditioner_floor)
            floor = 1e-8 if metric == "physical" else .01
            denominator = np.where(abs(denominator) < floor,
                                   np.where(denominator < 0, -floor, floor), denominator)
            return residual/denominator

        def progress(env):
            if progress_callback is not None:
                progress_callback(dict(
                    cycle=int(env["icyc"]), matrix_actions=actions,
                    lowest_curvature=float(env["e"][0]),
                    residual=float(env["dx_norm"][0]),
                    metric=metric,
                ))

        # All-electron core gaps can exceed valence gaps by three orders of
        # magnitude. Uniform random trials waste their weight on core
        # excitations. Retain full-space support while emphasizing the same
        # inverse kinetic diagonal used by conventional SCF stability solvers.
        weights = 1/(np.maximum(2*abs(diagonal), 1e-3)*scale)
        def capture_subspace(values, vectors, roots, env):
            saved.capture(env["xs"], env["ax"], persist=env["icyc"] % 4 == 0)
            return values, vectors, np.arange(len(values))

        initial = [weights, weights*np.sin(np.arange(n)+1.),
                   weights*np.cos((np.arange(n)+1.)*np.sqrt(2.))]
        for index in np.argsort(diagonal)[:min(12,n)]:
            direction = np.zeros(n)
            direction[index] = 1.
            initial.append(direction)
        if saved.basis is not None:
            initial = list(saved.basis)+initial
        _, values, vectors = lib.davidson1(
            lambda vectors: [action(v) for v in vectors], initial, precondition,
            tol=1e-12 if metric == "physical" else 1e-10,
            tol_residual=residual_tolerance, max_cycle=maximum_iterations,
            # PySCF drops a trial when its squared residual is below lindep.
            # Keep that floor below the requested residual tolerance.
            lindep=(0.1 * residual_tolerance)**2,
            max_space=min(n, subspace_dimension), nroots=min(nroots, n), verbose=0, callback=progress, pick=capture_subspace,
        )
        eigenvalue, vector = float(values[0]), vectors[0]
    saved.save()
    # Always certify the final eigenpair with a fresh physical matrix action;
    # a cached subspace or a restart approximation cannot certify itself.
    residual = float(np.linalg.norm(fresh_action(vector) - eigenvalue * vector))
    status = (
        "unstable" if eigenvalue + residual < -1.0e-7 else
        "stable" if residual <= residual_tolerance and (
            eigenvalue-residual > 1e-7 if metric == "physical" else eigenvalue-residual >= -1e-7
        ) else "inconclusive"
    )
    physical = scale * vector
    physical /= np.linalg.norm(physical)
    report = dict(
        status=status, dimension=n, sector="common-orbital-integer-occupancy",
        lowest_preconditioned_curvature=eigenvalue,
        preconditioned_residual=residual,
        eigensolver="Davidson with absolute residual certification",
        matrix_actions=actions, curvature_tolerance=1e-7,
        subspace_dimension=min(n, subspace_dimension),
        metric=metric, requested_roots=nroots,
        reused_matrix_actions=saved.reused_actions, operator_sha256=operator_key,
        minimum_class="positive" if eigenvalue-residual > 1e-7 else "nonnegative-within-tolerance",
        mode_rayleigh_hartree=float(2 * physical @ hop(physical)),
        orbital_gradient_norm=float(np.linalg.norm(gradient)),
        orbital_gradient_maximum=float(np.max(abs(gradient))),
    )
    if metric == "physical":
        report["lowest_curvature_hartree"] = report.pop("lowest_preconditioned_curvature")
        report["residual_hartree"] = report.pop("preconditioned_residual")
        report["curvature_tolerance_hartree"] = report.pop("curvature_tolerance")
    occ = mf.mo_occ
    if open_shell:
        occupied_a, occupied_b = occ > 0, occ == 2
        mask = ((~occupied_a)[:, None] & occupied_a) | ((~occupied_b)[:, None] & occupied_b)
    else:
        mask = (occ == 0)[:, None] & (occ > 0)

    def rotated(amplitude):
        rotation = np.zeros((len(occ), len(occ)))
        rotation[mask] = physical * amplitude
        return mf.mo_coeff @ expm(rotation - rotation.T)

    return report, rotated


def one_reference(task):
    from pyscf import dft, gto, lib, scf
    import pyscf

    case, multiplicity, directory, source_directory = task
    directory, source_directory = Path(directory), Path(source_directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = case["name"] + f"-m{multiplicity}"
    request = dict(
        schema="matrix.spin.PBE0-spin-adapted-reference.v1", case=case,
        multiplicity=multiplicity, method="PBE0", basis="def2-tzvp",
        grid_level=3, density_fitting="def2-universal-jkfit",
        temperature_kelvin=0.0, occupations="integer",
        orbital_constraint="RKS" if multiplicity == 1 else "ROKS",
        pyscf_version=pyscf.__version__, maximum_attempts=3,
        maximum_newton_cycles=40, maximum_stability_iterations=100,
        newton_gradient_tolerance=3.0e-7,
        energy_gradient_maximum_gate=1.0e-6,
        maximum_scf_cycles=120,
        stability_eigensolver="Davidson-absolute-residual",
    )
    key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    record, checkpoint = directory / (name + ".json"), directory / (name + ".chk")
    if record.exists():
        cached = json.loads(record.read_text())
        if cached["request_sha256"] != key:
            scientific_fields = (
                "case", "multiplicity", "method", "basis", "grid_level",
                "density_fitting", "temperature_kelvin", "occupations",
                "orbital_constraint", "pyscf_version",
            )
            if not cached["reference_qualified"] or any(
                cached["request"][field] != request[field] for field in scientific_fields
            ):
                raise ValueError("incompatible spin-adapted reference")
            # A completed certificate remains evidence for the same physical
            # reference when only its numerical acquisition algorithm changes.
            # Preserve its original request, provenance and bytes.
        return cached
    owner = directory / (name + ".request.json")
    if owner.exists() and json.loads(owner.read_text())["request_sha256"] != key:
        raise ValueError("incompatible spin-adapted checkpoint request")
    atomic_json(owner, dict(request=request, request_sha256=key))
    lib.num_threads(4)
    mol = gto.M(
        atom=list(zip(case["atoms"], case["coordinates_angstrom"])),
        basis=request["basis"], charge=case["charge"], spin=multiplicity - 1,
        unit="Angstrom", verbose=0, max_memory=4000,
    )
    mf = (dft.RKS(mol) if multiplicity == 1 else dft.ROKS(mol)).density_fit(
        auxbasis=request["density_fitting"]
    )
    mf.xc, mf.grids.level = "PBE0", 3
    mf.chkfile = str(checkpoint)
    mf.conv_tol, mf.conv_tol_grad = 2.0e-10, 3.0e-7
    source = checkpoint if checkpoint.exists() else source_directory / (name + ".chk")
    if not source.exists():
        raise ValueError("a preserved electronic checkpoint is required as seed")
    old_mol, old = scf.chkfile.load_scf(str(source))
    if old is None and source == checkpoint:
        source = source_directory / (name + ".chk")
        old_mol, old = scf.chkfile.load_scf(str(source))
    if old_mol.nao != mol.nao or old_mol.atom_symbol(0) != "Fe" or not np.allclose(old_mol.atom_coords(), mol.atom_coords(), atol=1e-12, rtol=0):
        raise ValueError("reference seed geometry/basis mismatch")
    old_coeff, old_occ = np.asarray(old["mo_coeff"]), np.asarray(old["mo_occ"])
    if old_coeff.ndim == 3:
        from scipy.linalg import eigh

        density = sum((c * f) @ c.T for c, f in zip(old_coeff, old_occ))
        _, natural = eigh(density, mf.get_ovlp(), type=2)
        coefficients = natural[:, ::-1]
    else:
        coefficients = old_coeff
    occ = np.zeros(mol.nao)
    na, nb = mol.nelec
    occ[:nb], occ[nb:na] = 2, 1

    def gradient():
        # Building a response kernel just to obtain the gradient would cache
        # the full XC Hessian unnecessarily. The SCF owner supplies this
        # identical physical derivative directly from its unshifted Fock.
        fock = mf.get_fock(dm=mf.make_rdm1(), level_shift_factor=0.0)
        return 2*np.asarray(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock))

    def save_progress(env, phase):
        atomic_json(directory / (name + ".progress.json"), dict(
            attempt=attempt, phase=phase,
            cycle=int(env.get("imacro", env.get("cycle", -1))),
            energy_hartree=float(env["e_tot"]),
        ))
        current = env.get("mo_coeff")
        if current is not None:
            destination = directory / (name + ".orbital-progress.npz")
            temporary = destination.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, coefficients=np.asarray(current),
                                    request_sha256=np.array(key))
            temporary.replace(destination)

    progress_path = directory / (name + ".orbital-progress.npz")
    if progress_path.exists():
        with np.load(progress_path, allow_pickle=False) as archive:
            if str(archive["request_sha256"]) != key:
                raise ValueError("incompatible partial orbital checkpoint")
            coefficients = archive["coefficients"].copy()
    attempts = []
    for attempt in range(request["maximum_attempts"]):
        # Restart files can already satisfy the physical stationarity gate
        # even if the optimizer stopped on its stricter norm criterion.
        # Certify the actual common-orbital energy gradient before repeating
        # any SCF work; an optimizer boolean alone is not a proof of failure.
        mf.mo_coeff, mf.mo_occ = coefficients, occ
        stationary_seed = float(np.max(abs(gradient()), initial=0.0)) < 1e-6
        if not stationary_seed:
            mf.max_cycle = request["maximum_scf_cycles"]
            mf.callback = lambda env: save_progress(env, "SCF")
            mf.kernel(dm0=mf.make_rdm1(coefficients, occ))
            if np.max(abs(gradient()), initial=0.0) >= 1e-6:
                solver = mf.newton()
                solver.max_cycle = request["maximum_newton_cycles"]
                solver.callback = lambda env: save_progress(env, "Newton")
                solver.kernel(mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
                mf.mo_coeff, mf.mo_occ, mf.mo_energy = solver.mo_coeff, solver.mo_occ, solver.mo_energy
        coefficients = mf.mo_coeff
        g = gradient()
        if np.max(abs(g), initial=0.0) >= 1e-6:
            attempts.append(dict(attempt=attempt, converged=False,
                                 energy_gradient_maximum=float(np.max(abs(g)))))
            continue
        stability, rotate = restricted_orbital_stability(
            mf, progress_callback=lambda d: atomic_json(directory / (name+".stability-progress.json"), d)
        )
        density = np.asarray(mf.make_rdm1())
        if density.ndim == 2:
            density = np.array([density, density]) / 2.0
        overlap = mf.get_ovlp()
        counts = np.einsum("sij,ij->s", density, overlap)
        sz = (counts[0] - counts[1]) / 2.0
        s2 = float(sz * sz + counts.sum() / 2.0 - np.trace(density[0] @ overlap @ density[1] @ overlap))
        energy = float(mf.energy_tot(dm=mf.make_rdm1()))
        energies, canonical = mf.canonicalize(mf.mo_coeff, mf.mo_occ)
        scf.chkfile.dump_scf(mol, str(checkpoint), energy, energies, canonical, mf.mo_occ)
        entry = dict(
            attempt=attempt, converged=True, energy_hartree=energy,
            stationary_seed_reused=stationary_seed,
            spin_square=s2, channel_electrons=counts.tolist(), stability=stability,
            checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        )
        attempts.append(entry)
        if stability["status"] == "stable" and stability.get("orbital_gradient_maximum", 0.0) < 1e-6:
            break
        if stability["status"] == "unstable" and rotate is not None:
            coefficients = rotate(0.2)
        elif stability["status"] == "inconclusive":
            # The same unchanged Hessian must not be recomputed as another
            # SCF attempt. Retain this result for a declared eigensolver retry.
            break
    acceptable = [a for a in attempts if a["converged"] and a["stability"]["status"] == "stable" and a["stability"].get("orbital_gradient_maximum", 0.0) < 1e-6 and abs(a["spin_square"] - (multiplicity**2 - 1)/4.0) < 1e-6]
    selected = min(acceptable, key=lambda a: a["energy_hartree"]) if acceptable else None
    result = dict(request=request, request_sha256=key, reference_qualified=bool(acceptable), selected=selected, attempts=attempts, source_checkpoint=str(source))
    atomic_json(record, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("electronic calculations require verified Oracle")
    if not 1 <= args.workers <= 8:
        raise ValueError("one to eight workers required")
    cases = [c for c in iron_calibration_panel() if c["split"] == "holdout" and (args.case is None or c["name"] == args.case)]
    if not cases:
        raise ValueError("no selected holdout case")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(c, m, str(args.output), str(args.seeds)) for c in cases for m in c["multiplicities"]]
    atomic_json(args.output / "plan.json", dict(
        schema="matrix.spin.spin-adapted-validation-plan.v1", cases=cases,
        maximum_states=len(tasks), workers=args.workers,
        training_parameters_frozen=True, production_profile_promoted=False,
    ))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(one_reference, task) for task in tasks]):
            result = future.result()
            print(result["request"]["case"]["name"], result["request"]["multiplicity"], result["reference_qualified"], flush=True)


if __name__ == "__main__":
    main()
