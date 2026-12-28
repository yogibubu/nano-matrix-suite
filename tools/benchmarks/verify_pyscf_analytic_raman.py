"""Remote-only fixed-model analytic/finite-difference pyridine Raman check."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

BOHR = 0.529177210903


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def load_reference(args):
    reference = json.loads((args.source / "reference.json").read_text())
    return reference


def make_reference(args, coords, directory, source_checkpoint=None):
    import pyscf
    from pyscf import dft, gto, lib, scf
    from pyscf.gto.basis import parse_gaussian

    lib.num_threads(args.threads)
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "scf.json"
    checkpoint_path = directory / "scf.chk"
    reuse_available = status_path.exists() and checkpoint_path.exists()
    reference = load_reference(args)
    basis = {}
    for block in (args.source / "jun-cc-pVTZ.gbs").read_text().split("****"):
        if block.strip():
            lines = block.strip().splitlines()
            basis[lines[0].split()[0]] = parse_gaussian.parse("\n".join(lines[1:]))
    mol = gto.M(
        atom=list(zip(reference["symbols"], coords, strict=True)),
        unit="Angstrom",
        basis=basis,
        verbose=4,
        max_memory=50000,
        output=str(directory / ("derivative.log" if reuse_available else "electronic.log")),
    )
    mf = dft.RKS(mol)
    mf.xc = args.xc
    mf.grids.level = 4
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.conv_tol_cpscf = 1e-10
    mf.max_cycle = 100
    mf.chkfile = str(directory / "scf.chk")
    signature = dict(
        xc=args.xc,
        geometry_angstrom=np.asarray(coords).tolist(),
        grid_level=4,
        basis_sha256=hashlib.sha256((args.source / "jun-cc-pVTZ.gbs").read_bytes()).hexdigest(),
        pyscf_version=pyscf.__version__,
        density_fitting=False,
        energy_tolerance=mf.conv_tol,
        gradient_tolerance=mf.conv_tol_grad,
    )
    if reuse_available:
        status = json.loads(status_path.read_text())
        if status["signature"] != signature:
            raise RuntimeError("Stored SCF has a different model; do not overwrite it")
        mf.__dict__.update(scf.chkfile.load(mf.chkfile, "scf"))
        mf.converged = True
        return mf
    checkpoint = Path(mf.chkfile)
    if not checkpoint.exists() and source_checkpoint is not None:
        checkpoint = source_checkpoint
    density = mf.from_chk(str(checkpoint), project=True) if checkpoint.exists() else None
    mf.kernel(dm0=density)
    if not mf.converged:
        raise RuntimeError("SCF did not converge; retained checkpoint")
    write(status_path, dict(signature=signature, energy_hartree=float(mf.e_tot), converged=True))
    return mf


def assembled_tda_response(mf, *, tolerance):
    """Cache PySCF's same complete A; reuse the existing damped GMRES owner."""
    from matrix_pyscf.optical_response import restricted_response_data
    from matrix_pyscf.damped_response import PySCFIterativePolarizability

    data = restricted_response_data(mf, approximation="tda", max_excitations=8000)
    response = PySCFIterativePolarizability(mf, tolerance=tolerance)
    if not np.allclose(data.dipole_ov.reshape(3, -1), response.dipoles, rtol=0, atol=1e-12):
        raise RuntimeError("Native assembled and matrix-free dipoles differ")
    response.apply = data.a.reshape(len(response.diagonal), -1).__matmul__
    response.metadata["response_backend"] = "native PySCF complete assembled TDA operator; unchanged GMRES"
    return response


def main():
    if platform.node() != "oracle.sns.it":
        raise RuntimeError("Run the electronic qualification on Oracle only")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("qualify", "analytic", "fd", "compare", "export", "dense-check"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--xc", choices=("B3LYP", "CAM-B3LYP"), required=True)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-threads", type=int, default=8)
    parser.add_argument("--band", choices=("1", "12", "9a", "8a"))
    parser.add_argument("--side", choices=("minus", "plus"))
    parser.add_argument("--assembled", action="store_true")
    args = parser.parse_args()
    root = args.output / args.xc.lower()
    root.mkdir(parents=True, exist_ok=True)
    r = load_reference(args)
    directions = np.asarray(r["modes"])
    xyz = np.asarray(r["coordinates_angstrom"])
    laser, damping = r["laser_nm"], r["damping_hartree"]
    started = time.monotonic()
    if args.action == "qualify":
        from matrix_chem import MolecularGeometry
        from matrix_chem.symmetry import analyze_molecular_symmetry, cartesian_operation_matrix

        symmetry = analyze_molecular_symmetry(
            MolecularGeometry(tuple(r["symbols"]), xyz, charge=0, multiplicity=1),
            distance_tolerance=1e-6,
            inertia_tolerance=1e-6,
            max_rotation_order=6,
        )
        rows = []
        for band, direction in zip(r["wilson"], directions, strict=True):
            maps = []
            for operation in symmetry.operations:
                matrix = cartesian_operation_matrix(
                    operation.rotation,
                    np.asarray(operation.permutation) - 1,
                )
                if np.max(abs(matrix @ direction.ravel() + direction.ravel())) < 1e-9:
                    maps.append(operation.label)
            rows.append(dict(band=band, negative_equivalent_operations=maps))
        write(
            root / "displacement-qualification.json",
            dict(
                point_group=symmetry.point_group,
                modes=rows,
                single_step_angstrom_sqrt_amu=r["step_angstrom_sqrt_amu"],
            ),
        )
        if any(row["negative_equivalent_operations"] for row in rows):
            raise RuntimeError("Transform the symmetry-equivalent point instead of reacquiring it")
        print(args.xc, "DISPLACEMENTS_QUALIFIED", symmetry.point_group, flush=True)
    elif args.action == "analytic":
        from matrix_pyscf.raman_gradient import AnalyticTDAPolarizabilityGradient

        mf = make_reference(args, xyz, root / "reference", args.source / "molecule/1-minus/scf.chk")
        model = AnalyticTDAPolarizabilityGradient(
            mf,
            workers=args.workers,
            worker_threads=args.worker_threads,
        )
        # Save the already converged field response before nuclear derivatives.
        # A derivative continuation must not repeat these six expensive solves.
        response_key = dict(
            scf=json.loads((root / "reference/scf.json").read_text()),
            checkpoint_sha256=hashlib.sha256((root / "reference/scf.chk").read_bytes()).hexdigest(),
            laser_nm=laser, damping_hartree=damping,
            owners={
                name: hashlib.sha256(Path(__import__(
                    "matrix_pyscf." + name, fromlist=["__file__"]
                ).__file__).read_bytes()).hexdigest()
                for name in ("damped_response", "tda_operator")
            },
        )
        cache = root / "reference/field-response.npz"
        status = root / "reference/field-response.json"
        if cache.exists() and status.exists():
            saved = json.loads(status.read_text())
            if saved["key"] != response_key:
                raise RuntimeError("Stored field response has a different reference; preserve it")
            with np.load(cache) as data:
                field_alpha = data["alpha"]
                model.provider.response_vectors = data["vectors"]
            model.provider.diagnostics = saved["diagnostics"]
        else:
            field_alpha = model.provider.tensor(laser_nm=laser, damping_hartree=damping)
            temporary = root / "reference/field-response.partial.npz"
            np.savez(temporary, alpha=field_alpha, vectors=model.provider.response_vectors)
            temporary.replace(cache)
            write(status, dict(key=response_key, diagnostics=model.provider.diagnostics))
        # The provider and its vectors remain the native qualified solver;
        # only this frozen benchmark response is reused for the derivative.
        model.provider.tensor = lambda **kwargs: field_alpha
        alpha, gradient = model.tensor_and_gradient(laser_nm=laser, damping_hartree=damping)
        modes = np.einsum("Nxij,kNx->kij", gradient, directions, optimize=True) / BOHR
        temporary = root / "analytic.partial.npz"
        np.savez(temporary, alpha=alpha, gradient=gradient, modes=modes)
        temporary.replace(root / "analytic.npz")
        write(
            root / "analytic.json",
            dict(
                xc=args.xc,
                approximation="singlet TDA",
                density_fitting=False,
                grid_level=4,
                laser_nm=laser,
                damping_hartree=damping,
                geometry_angstrom=xyz.tolist(),
                bands=r["wilson"],
                derivative="analytic",
                nuclear_displacements=0,
                diagnostics=model.diagnostics,
                elapsed_seconds=time.monotonic() - started,
                host=platform.node(),
                reference_sha256=hashlib.sha256(
                    (args.source / "reference.json").read_bytes()
                ).hexdigest(),
            ),
        )
        print(args.xc, "ANALYTIC_COMPLETE", time.monotonic() - started, flush=True)
    elif args.action == "fd":
        import fcntl

        from matrix_pyscf.damped_response import PySCFIterativePolarizability

        if args.band is None or args.side is None:
            parser.error("FD requires one identified band and side")
        qualification = json.loads((root / "displacement-qualification.json").read_text())
        if any(row["negative_equivalent_operations"] for row in qualification["modes"]):
            raise RuntimeError("A symmetry-equivalent displacement must not be reacquired")
        point = root / f"{args.band}-{args.side}"
        point.mkdir(parents=True, exist_ok=True)
        point_lock = (point / "point.lock").open("a")
        fcntl.flock(point_lock.fileno(), fcntl.LOCK_EX)
        if (point / "response.json").exists():
            print("Reusing", point, flush=True)
            return
        k = r["wilson"].index(args.band)
        sign = -1 if args.side == "minus" else 1
        coords = xyz + sign * r["step_angstrom_sqrt_amu"] * directions[k]
        # The four fully symmetric pyridine directions do not have a
        # sign-reversing reference operation; qualification is recorded below.
        mf = make_reference(args, coords, point, root / "reference/scf.chk")
        response = (
            assembled_tda_response(mf, tolerance=1e-10)
            if args.assembled else PySCFIterativePolarizability(mf, tolerance=1e-10)
        )
        record = response.record(laser_nm=laser, damping_hartree=damping)
        record.update(
            elapsed_seconds=time.monotonic() - started,
            density_fitting=False,
            step_angstrom_sqrt_amu=r["step_angstrom_sqrt_amu"],
        )
        write(point / "response.json", record)
        print(args.xc, args.band, args.side, "FD_COMPLETE", flush=True)
    elif args.action == "dense-check":
        import shutil
        directory = root / "assembled-control"
        directory.mkdir(exist_ok=True)
        for name in ("scf.chk", "scf.json"):
            if not (directory / name).exists():
                shutil.copyfile(root / "reference" / name, directory / name)
        mf = make_reference(args, xyz, directory)
        response = assembled_tda_response(mf, tolerance=1e-9)
        actual = response.tensor(laser_nm=laser, damping_hartree=damping)
        with np.load(root / "reference/field-response.npz") as data:
            expected, vectors = data["alpha"], data["vectors"]
        residuals = []
        z = 45.5633525 / laser + 1j * damping
        for sign, branch in zip((-1, 1), vectors, strict=True):
            for vector, rhs in zip(branch, response.dipoles, strict=True):
                residuals.append(float(np.linalg.norm(response.apply(vector) + sign*z*vector - rhs)/np.linalg.norm(rhs)))
        error = float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
        result = dict(
            scope="Same converged pyridine reference: native assembled and matrix-free TDA operators",
            relative_tensor_error=error, native_vector_residuals=residuals,
            passed=error<1e-8 and max(residuals)<1e-8,
            scf_cycles=0, elapsed_seconds=time.monotonic()-started,
        )
        write(root / "assembled-control.json", result)
        print(json.dumps(result, indent=2), flush=True)
        if not result["passed"]:
            raise RuntimeError("The assembled operator does not reproduce the native response")
    elif args.action == "export":
        comparison = json.loads((root / "comparison.json").read_text())
        if not comparison["passed"]:
            raise RuntimeError("Do not export a failed molecular qualification")
        with np.load(root / "analytic.npz") as data:
            arrays = {
                name: np.stack((data[name].real, data[name].imag), axis=-1).tolist()
                for name in ("alpha", "gradient", "modes")
            }
        records = {
            band: {
                side: json.loads((root / f"{band}-{side}/response.json").read_text())
                for side in ("minus", "plus")
            }
            for band in r["wilson"]
        }
        write(root / "qualified-control.json", dict(
            schema="matrix.pyscf.analytic_raman_control.v1",
            xc=args.xc, approximation="singlet TDA", density_fitting=False,
            basis="jun-cc-pVTZ", laser_nm=laser, damping_hartree=damping,
            complex_storage="last axis: real, imaginary",
            alpha_au=arrays["alpha"], gradient_au_per_bohr=arrays["gradient"],
            modes_au_per_angstrom_sqrt_amu=arrays["modes"],
            bands=r["wilson"], comparison=comparison,
            analytic_diagnostics=json.loads((root / "analytic.json").read_text()),
            reference_scf=json.loads((root / "reference/scf.json").read_text()),
            finite_displacement_polarizabilities=records,
        ))
        print(args.xc, "QUALIFIED_DATA_EXPORTED", flush=True)
    else:
        analytical = np.load(root / "analytic.npz")["modes"]
        finite = []
        for band in r["wilson"]:
            values = []
            for side in ("minus", "plus"):
                rec = json.loads((root / f"{band}-{side}/response.json").read_text())
                tensor = np.asarray(rec["tensor_au"])
                values.append(tensor[:, :, 0] + 1j * tensor[:, :, 1])
            finite.append((values[1] - values[0]) / (2 * r["step_angstrom_sqrt_amu"]))
        finite = np.asarray(finite)
        rows = []
        for band, a, f in zip(r["wilson"], analytical, finite, strict=True):
            rows.append(
                dict(
                    band=band,
                    max_abs_error=float(np.max(abs(a - f))),
                    relative_frobenius_error=float(np.linalg.norm(a - f) / np.linalg.norm(f)),
                    real_error=float(np.linalg.norm(a.real - f.real) / np.linalg.norm(f.real)),
                    imaginary_error=float(np.linalg.norm(a.imag - f.imag) / np.linalg.norm(f.imag)),
                )
            )
        result = dict(
            xc=args.xc,
            approximation="singlet TDA",
            density_fitting=False,
            units="bohr^3/(angstrom sqrt(amu))",
            single_step=r["step_angstrom_sqrt_amu"],
            laser_nm=laser,
            damping_hartree=damping,
            bands=rows,
            passed=all(
                row["relative_frobenius_error"] < 0.003 and row["imaginary_error"] < 0.003
                for row in rows
            ),
        )
        write(root / "comparison.json", result)
        print(json.dumps(result, indent=2), flush=True)
        if not result["passed"]:
            raise RuntimeError("The fixed-step molecular comparison did not qualify")


if __name__ == "__main__":
    main()
