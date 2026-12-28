"""Evaluate only independently qualified analytic fits in the shared DVR."""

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
    for source in sorted((root / "packages").glob("*/src")):
        sys.path.insert(0, str(source))
    import numpy as np
    from scipy.special import logsumexp
    from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG
    from matrix_dvr.contact_periodic_eg import ContactCorrectedPeriodicEG
    from matrix_dvr.msr import periodic_rotor_levels

    folder = job / "output/master_equation/soft_motions"
    fits = json.loads((folder / "fit_qualification.json").read_text())
    samples = json.loads((folder / "samples.json").read_text())
    source = {r["name"]: r for r in samples["profiles"]}
    completion = folder.parent / 'polar_completion'
    completion_path = completion / 'qualification.json'
    polar_certificate_sha256 = None
    if completion_path.exists():
        certificate = json.loads(completion_path.read_text())
        artifact = completion / 'periodic_surface.json'
        acquired = completion / 'samples.json'
        if (not certificate['qualified'] or
                hashlib.sha256(artifact.read_bytes()).hexdigest() != certificate['artifact_sha256'] or
                hashlib.sha256(acquired.read_bytes()).hexdigest() != certificate['sample_sha256']):
            raise ValueError('current qualified polar completion and unchanged artifacts required')
        import matrix_zaff
        matrix_zaff.__path__.insert(0, str(root / 'packages/matrix-zaff/src/matrix_zaff'))
        polar_certificate_sha256 = hashlib.sha256(completion_path.read_bytes()).hexdigest()
        source['fragment_COM_polar'] = json.loads(acquired.read_text())['profiles'][0]
        fits['profiles'] = [dict(r, model=json.loads(artifact.read_text()), qualified=True)
                            if r['name'] == 'fragment_COM_polar' else r for r in fits['profiles']]
    elif (folder.parent / 'polar_two_node_refinement/qualification.json').exists():
        extension = json.loads((folder.parent / 'polar_two_node_refinement/qualification.json').read_text())
        if not extension['qualified']:
            raise ValueError('failed extended polar check requires a qualified completion; old fit cannot be reused')
    output = []
    temperatures = np.array([200.0, 250.0, 298.0, 350.0, 400.0, 500.0, 600.0])
    beta = 1.4387768775039338 / temperatures
    for result in fits["profiles"]:
        if not result["qualified"]:
            continue
        schema=result['model'].get('schema')
        if schema == 'matrix.dvr.anchored_periodic_eg.v1':
            model = AnchoredPeriodicEG.from_dict(result['model'])
        elif schema == 'matrix.dvr.positive_stiffness_periodic_eg.v1':
            model = PositiveStiffnessPeriodicEG.from_dict(result['model'])
        elif schema == 'matrix.dvr.contact_corrected_periodic_eg.v1':
            model = ContactCorrectedPeriodicEG.from_dict(result['model'])
        else:
            continue
        moment = source[result["name"]]["effective_mass_or_inertia_amu_A2"]
        levels = []
        partition = []
        basis_sizes=(159,239) if schema in ('matrix.dvr.positive_stiffness_periodic_eg.v1',
            'matrix.dvr.contact_corrected_periodic_eg.v1') else (79,119)
        for basis in basis_sizes:
            grid = np.linspace(0.0, 2 * np.pi, 8 * basis, endpoint=False)
            potential = model.evaluate(grid)
            spectrum = periodic_rotor_levels(
                moment, 1, 0.0, phi_rad=grid, potential_cm=potential, basis_size=basis
            ) + min(potential)
            levels.append(spectrum)
            partition.append(logsumexp(-beta[:, None] * spectrum, axis=1))
        low_error = float(max(abs(levels[0][:20] - levels[1][:20])))
        thermal = float(max(abs(np.expm1(partition[0] - partition[1]))))
        qualified = low_error < 0.1 and thermal < 0.01
        np.savez_compressed(
            folder / (result["name"] + "_DVR.npz"),
            levels_cm=levels[-1],
            weights=np.ones(len(levels[-1])),
            temperatures_K=temperatures,
            log_partition=partition[-1],
        )
        output.append(
            dict(
                name=result["name"],
                qualified=qualified,
                levels_cm=levels[-1][:20].tolist(),
                basis_sizes=list(basis_sizes),
                lowest_20_level_max_change_cm=low_error,
                partition_max_relative_change=thermal,
                reference_inertia_amu_A2=moment,
                grid_source="qualified analytic fit only",
                new_source_evaluations=0,
            )
        )
        print(result["name"], "DVR", qualified, "levels", levels[-1][:5], flush=True)
    report = dict(
        schema="matrix.master_equation.complex_soft_motion_DVR.v1",
        profiles=output,
        qualified_profile_count=sum(r["qualified"] for r in output),
        required_profile_count=4,
        complete_density_of_states_qualified=False,
        source_fit_sha256=hashlib.sha256(
            (folder / "fit_qualification.json").read_bytes()
        ).hexdigest(),
        new_electronic_jobs=0,
        new_source_evaluations=0,
        polar_completion_sha256=polar_certificate_sha256,
    )
    (folder / "DVR_qualification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
