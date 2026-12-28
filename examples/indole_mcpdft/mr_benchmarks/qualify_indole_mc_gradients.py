"""Matched-reference energy replay and finite-difference indole gradient tests."""
import argparse
import json
from pathlib import Path
import numpy as np
from pyscf import lib
from mc_pbe_gradients import energy_and_gradient
from indole_mc_surfaces import load_reference, displaced_reference
from verify_mc_pbe_gradients import host_check, sha


def _execution_resources():
    import os
    if os.environ.get('INDOLE_EXACT_RESOURCES'):
        from run_indole_cached import configure
        configure(json.loads(os.environ['INDOLE_EXACT_RESOURCES']))


def acquire_endpoint(reference, coordinates, folder, source_sha):
    """One restartable endpoint; also used by isolated spawned processes."""
    _execution_resources()
    host_check(); lib.num_threads(8)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    destination = folder/'energy.json'
    if destination.exists():
        record = json.loads(destination.read_text())
        assert record['source_sha256'] == source_sha
        return record['energies']
    model = load_reference(Path(reference), folder/'source_reference.log')
    shifted = displaced_reference(model, np.asarray(coordinates), folder)
    energies = [energy_and_gradient(shifted, s, with_gradient=False)[0] for s in range(3)]
    record = dict(energies=energies, source_sha256=source_sha)
    destination.write_text(json.dumps(record, indent=2)+'\n')
    return energies


def acquire_state(reference, output, state, expected, allow_refinement):
    _execution_resources()
    host_check(); lib.num_threads(8)
    reference, output = Path(reference), Path(output)
    source = Path(__file__).with_name('mc_pbe_gradients.py')
    fingerprint = sha(reference/'wavefunction.npz')
    point = output/f'analytic_state_{state}.json'
    if point.exists():
        row = json.loads(point.read_text())
        assert row['gradient_owner_sha256'] == sha(source)
        assert row['wavefunction_sha256'] == fingerprint
        return row
    model = load_reference(reference, output/f'reference_state_{state}.log')
    energy, gradient, info = energy_and_gradient(model, state)
    error = abs(energy-expected)
    if not allow_refinement and error > 1e-8:
        raise ValueError(f'Original energy replay failed: {error}')
    row = dict(state=state, energy_hartree=energy, gradient=gradient.tolist(), info=info,
               archived_energy_difference_hartree=energy-expected,
               gradient_owner_sha256=sha(source), wavefunction_sha256=fingerprint)
    if not allow_refinement:
        row['original_energy_error'] = error
    point.write_text(json.dumps(row, indent=2)+'\n')
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('baseline', type=Path)
    p.add_argument('qualification', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, choices=[1, 2], default=1)
    p.add_argument('--archived-reference', type=Path)
    p.add_argument('--gradient-workers', type=int, choices=[1, 2], default=1)
    a = p.parse_args(); host = host_check(); lib.num_threads(8)
    a.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('mc_pbe_gradients.py')
    gate = json.loads(a.qualification.read_text())
    assert gate['status'] == 'PASS'
    assert gate['request']['gradient_owner_sha256'] == sha(source)
    assert gate['request']['driver_sha256'] == sha(Path(__file__).with_name('verify_mc_pbe_gradients.py'))
    original = sha(a.reference/'wavefunction.npz')
    model = load_reference(a.reference, a.output/'reference.log')
    base = json.loads(a.baseline.read_text())['applications']['indole']
    if a.archived_reference:
        refined = json.loads((a.reference/'result.json').read_text())
        assert refined['status'] == 'PASS' and refined['original_reference_unchanged']
        archive_sha = sha(a.archived_reference/'wavefunction.npz')
        assert refined['request']['source_wavefunction_sha256'] == archive_sha
        archived = load_reference(a.archived_reference, a.output/'archive.log')
        np.testing.assert_array_equal(model.mol.atom_coords(), archived.mol.atom_coords())
        replay_file = a.output/'archive_replay.json'
        if replay_file.exists():
            replay = json.loads(replay_file.read_text())
            assert replay['gradient_owner_sha256'] == sha(source)
            assert replay['wavefunction_sha256'] == archive_sha
        else:
            energies = [energy_and_gradient(archived, s, with_gradient=False)[0] for s in range(3)]
            expected = np.diag(base['operator_hartree'])
            np.testing.assert_allclose(energies, expected, atol=1e-8, rtol=0)
            replay = dict(energies_hartree=energies, errors_hartree=abs(energies-expected).tolist(),
                          gradient_owner_sha256=sha(source), wavefunction_sha256=archive_sha)
            replay_file.write_text(json.dumps(replay, indent=2)+'\n')
    analytic_file = a.output/'analytic.json'
    if analytic_file.exists():
        analytic = json.loads(analytic_file.read_text())
        assert analytic['gradient_owner_sha256'] == sha(source)
        assert analytic['wavefunction_sha256'] == original
    else:
        if a.gradient_workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=a.gradient_workers,
                    mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(acquire_state, a.reference, a.output, state,
                     base['operator_hartree'][state][state], bool(a.archived_reference)) for state in range(3)]
                rows = []
                for future in as_completed(futures):
                    row = future.result(); rows.append(row)
                    print('INDOLE_ANALYTIC_STATE', row['state'], row['energy_hartree'], flush=True)
            rows.sort(key=lambda row: row['state'])
        else:
            rows = [acquire_state(a.reference, a.output, state,
                    base['operator_hartree'][state][state], bool(a.archived_reference)) for state in range(3)]
        analytic = dict(gradient_owner_sha256=sha(source), wavefunction_sha256=original, states=rows)
        analytic_file.write_text(json.dumps(analytic, indent=2)+'\n')
    xyz = model.mol.atom_coords()
    directions = []
    for i, j in [(0, 9), (1, 2), (4, 7)]:
        d = np.zeros_like(xyz); bond = xyz[j]-xyz[i]; bond /= np.linalg.norm(bond)
        d[i] = -bond/np.sqrt(2); d[j] = bond/np.sqrt(2); directions.append(d)
    rng = np.random.default_rng(62524)
    d = rng.normal(size=xyz.shape); d -= d.mean(axis=0); d /= np.linalg.norm(d)
    directions.append(d)
    request = dict(host=host, source_sha256=sha(source), driver_sha256=sha(__file__),
                   helper_sha256=sha(Path(__file__).with_name('indole_mc_surfaces.py')),
                   reference_sha256=original, states=['S0', 'Lb', 'La'], CAS=[10, 9],
                   archived_reference_sha256=sha(a.archived_reference/'wavefunction.npz')
                        if a.archived_reference else None,
                   refined_reference_report_sha256=sha(a.reference/'result.json')
                        if a.archived_reference else None,
                   basis='jun-cc-pVTZ from original checkpoint', grid_level=4,
                   steps_bohr=[.002, .001], directions=[d.tolist() for d in directions],
                   gradient_error_limit=1e-5, finite_difference_points=16,
                   simultaneous_endpoint_workers=a.workers, threads_per_worker=int(lib.num_threads()),
                   simultaneous_gradient_workers=a.gradient_workers,
                   state_following='transition-density overlap >= 0.7; common equal weights',
                   additional_electronic_points_on_failure=False)
    (a.output/'request.json').write_text(json.dumps(request, indent=2)+'\n')
    if a.workers > 1:
        # Spawn avoids forking an initialized OpenMP/BLAS runtime. Each child
        # starts from the same immutable reference and owns a distinct point.
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers,
                mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {}
            for di, direction in enumerate(directions):
                for step in [.002, .001]:
                    for sign in [-1, 1]:
                        folder = a.output/f'd{di}_{step}_{sign}'
                        future = pool.submit(acquire_endpoint, a.reference,
                            (xyz+sign*step*direction).tolist(), folder, sha(source))
                        futures[future] = str(folder)
            for future in as_completed(futures):
                future.result()
                print('INDOLE_ENDPOINT_COMPLETE', futures[future], flush=True)
    rows = []
    for di, direction in enumerate(directions):
        for step in [.002, .001]:
            endpoints = []
            for sign in [-1, 1]:
                folder = a.output/f'd{di}_{step}_{sign}'
                endpoint = folder/'energy.json'
                if endpoint.exists():
                    record = json.loads(endpoint.read_text())
                    assert record['source_sha256'] == sha(source)
                    es = record['energies']
                else:
                    es = acquire_endpoint(a.reference, xyz+sign*step*direction, folder, sha(source))
                endpoints.append(es)
            fd = (np.array(endpoints[1])-endpoints[0])/(2*step)
            ag = np.array([np.sum(np.array(r['gradient'])*direction) for r in analytic['states']])
            row = dict(direction=di, step_bohr=step, finite_difference=fd.tolist(),
                       analytic=ag.tolist(), errors=abs(fd-ag).tolist())
            rows.append(row)
            (a.output/'differences.json').write_text(json.dumps(rows, indent=2)+'\n')
            print('INDOLE_FINITE_DIFFERENCE', row, flush=True)
    maximum = max(max(row['errors']) for row in rows if row['step_bohr'] == .001)
    assert maximum < request['gradient_error_limit'], maximum
    assert sha(a.reference/'wavefunction.npz') == original
    report = dict(status='PASS', request=request, analytic=analytic,
                  differences=rows, max_error_hartree_per_bohr=maximum)
    (a.output/'qualification.json').write_text(json.dumps(report, indent=2)+'\n')
    print('INDOLE_GRADIENTS_PASS', maximum, flush=True)


if __name__ == '__main__':
    main()
