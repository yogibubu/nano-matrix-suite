"""Fit approved scalar nodes, using existing periodic and ZAFF radial owners."""

from pathlib import Path
import hashlib, json, subprocess, sys


def main():
    if (
        subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
        != "Mac Studio di Vincenzo"
    ):
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    job = root / "molecular"
    for pool in (job / "coordinate_owner/packages", root / "packages"):
        for source in sorted(pool.glob("*/src")):
            sys.path.insert(0, str(source))
    import numpy as np
    import matrix_architect
    import matrix_zaff

    matrix_architect.__path__.insert(
        0, str(root / "packages/matrix-architect/src/matrix_architect")
    )
    matrix_zaff.__path__.insert(0, str(root / "packages/matrix-zaff/src/matrix_zaff"))
    from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
    from matrix_dvr.rational_periodic_eg import fit_positive_stiffness_periodic_eg
    from matrix_architect.capture_refit import fit_contact_capture_energies
    from matrix_gaussian import read_gaussian_fchk
    from matrix_chem.geometry_alignment import kabsch_rotation
    from matrix_zaff.fragment_capture_tail import NeutralFragmentCaptureTail

    folder = job / "output/master_equation/soft_motions"
    samples = json.loads((folder / "samples.json").read_text())
    plan = json.loads((job / "output/master_equation/soft_motion_plan.json").read_text())
    x = np.load(job / "input/RC_hessian.npz")["xyz_A"]
    cm = 219474.6313705
    dipoles = []
    for name, part in (("methanol", slice(0, 6)), ("OH", slice(6, 8))):
        f = read_gaussian_fchk(job / "input" / f"{name}.fchk")
        rotation = kabsch_rotation(f.cartesian_coordinates_bohr * 0.529177210903, x[part])
        dipoles.append(f.dipole_moment_au @ rotation)
    tail = NeutralFragmentCaptureTail(
        *dipoles, 0.0, 0.0, 0.0, provenance="completed fragment dipoles; fixed physical C3"
    )
    c3 = float(tail.radial_jets(1.0, plan["profiles"][0]["direction"])[0])
    rc = json.loads((job / "input/RC.json").read_text())
    reference = json.loads((job / "input/reactant_asymptote.json").read_text())
    depth = (reference["reference_energy_hartree"] - rc["energy_hartree"]) * cm
    reports = []
    for row in samples["profiles"]:
        q = np.array(row["coordinates"])
        e = np.array(row["energies_cm"])
        mask = np.ones(5, bool)
        mask[row["validation_indices"]] = False
        if row["name"] == "fragment_separation":
            # The declared donor-H/acceptor-O contact is the radial interaction
            # centre. The COM distance remains the kinetic coordinate and the
            # argument of the independently supplied dipolar tail.
            direction = np.array(plan['profiles'][0]['direction'])
            contact = x[7]-x[1]
            projection = float(contact@direction)
            radial_reference = float(row['coordinates'][plan['profiles'][0]['reference_node_index']])
            model, audit = fit_contact_capture_energies(
                q,
                e,
                asymptote_cm=depth,
                c3_cm_angstrom3=c3,
                validation_indices=row["validation_indices"],
                contact_parallel_offset=projection-radial_reference,
                contact_perpendicular_squared=max(0.,float(contact@contact)-projection**2),
                provenance="approved 5-node analytic PES radial profile",
            )
            audit['interaction_contact_zero_based']=[1,7]
        else:
            radians = np.deg2rad(q)
            if row["name"] == "fragment_COM_polar":
                model, audit = fit_positive_stiffness_periodic_eg(
                    radians[mask],
                    e[mask],
                    origin=0.0,
                    gradient=row["reference_gradient_cm"],
                    curvature=row["reference_curvature_cm"],
                    coefficient_loss='minimax',
                )
            else:
                model, audit = fit_anchored_periodic_eg(
                    radians[mask],
                    e[mask],
                    None,
                    reference_energy_cm=0.0,
                    reference_torque_cm=row["reference_gradient_cm"],
                    reference_curvature_cm=row["reference_curvature_cm"],
                    fourier_degree=3,
                    reflection_even=True,
                )
            error = float(max(abs(model.evaluate(radians[~mask]) - e[~mask])))
            audit.update(
                held_out_error_cm=error,
                qualified=error <= 10
                and audit.get(
                    "energy_training_max_error_cm", audit.get("training_energy_max_error_cm")
                )
                <= 10,
                validation_indices=row["validation_indices"],
                model=model.to_dict(),
            )
            if row['name']=='fragment_COM_polar':
                from scipy.optimize import brentq
                grid=np.linspace(-np.pi,np.pi,4097)
                slopes=model.evaluate(grid,derivative=1)
                roots=[brentq(lambda a:model.evaluate(a,derivative=1),a,b)
                       for a,b,ga,gb in zip(grid[:-1],grid[1:],slopes[:-1],slopes[1:]) if ga*gb<0]
                minima=[r for r in roots if model.evaluate(r,derivative=2)>0]
                audit.update(stationary_angles_radian=roots,stable_minimum_count=len(minima))
                audit['qualified']=audit['qualified'] and len(minima)==1
        audit.update(name=row["name"], sample_count=5, new_source_evaluations=0)
        reports.append(audit)
        print(
            row["name"],
            "qualified",
            audit["qualified"],
            "held out",
            audit["held_out_error_cm"],
            flush=True,
        )
    result = dict(
        schema="matrix.master_equation.complex_soft_motion_fit.v1",
        qualified=all(r["qualified"] for r in reports),
        profiles=reports,
        source_samples_sha256=hashlib.sha256((folder / "samples.json").read_bytes()).hexdigest(),
        fixed_radial_C3_cm_A3=c3,
        separated_fragment_limit_cm=depth,
        DVR_started=False,
        new_source_evaluations=0,
        new_electronic_jobs=0,
        qualification_scope='fixed profile energy gates; not a complete molecular density of states',
        implementation_sha256={
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                root / "packages/matrix-architect/src/matrix_architect/capture_refit.py",
                root / "packages/matrix-dvr/src/matrix_dvr/anchored_periodic_eg.py",
                root / "packages/matrix-dvr/src/matrix_dvr/rational_periodic_eg.py",
                root / "packages/matrix-zaff/src/matrix_zaff/radial.py",
            ]
        },
        fragment_property_sha256={
            name: hashlib.sha256((job / "input" / f"{name}.fchk").read_bytes()).hexdigest()
            for name in ("methanol", "OH")
        },
        separated_fragment_reference_sha256=hashlib.sha256(
            (job / "input/reactant_asymptote.json").read_bytes()
        ).hexdigest(),
    )
    (folder / "fit_qualification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
