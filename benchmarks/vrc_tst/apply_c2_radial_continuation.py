"""Apply only the approved C2 exterior continuation to a frozen radial mean."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(previous, source, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    old_record = json.loads(previous.read_text())
    field = ScanCompletedPairInteraction.from_dict(old_record)
    shared = field.parent.pair
    if shared.to_dict().get('schema') != 'matrix.bane.shared_radial.v1' or field.patches:
        raise ValueError('frozen shared radial baseline with no completion required')
    before = shared.to_dict()
    shared.radial_continuation = 'quintic-c2'
    shared.__post_init__()
    after = shared.to_dict(); without_mode = dict(after); without_mode.pop('radial_continuation')
    if without_mode != before: raise ValueError('the fixed radial field was otherwise modified')
    output.mkdir(parents=True, exist_ok=True)
    target = output/'model.json'; record = field.to_dict()
    if target.exists() and json.loads(target.read_text()) != record:
        raise ValueError('saved continuation model changed')
    atomic_json_write(target, record, allow_nan=False)
    checks = {}; core_max = 0.; boundary_max = 0.
    old = ScanCompletedPairInteraction.from_dict(old_record).parent.pair
    for original, window in zip(old.windows, shared.windows):
        lo, hi = window.lo, window.hi; width = window.transition_width
        query = np.c_[np.linspace(lo, hi, 101), np.zeros(101)]
        for a, b in zip(original.correction(query), window.correction(query)):
            core_max = max(core_max, float(abs(a-b).max()))
        for radius, poly, jet, outer in ((lo, window.left, window.ends[0], lo-width),
                                        (hi, window.right, window.ends[1], hi+width)):
            for k in range(3):
                boundary_max = max(boundary_max, float(abs(poly.derivative(k)(radius)-jet[k])),
                                   float(abs(poly.derivative(k)(outer))))
    data = np.load(source/'fit_root_followed/endpoints.npz')
    x = data['xyz'][np.r_[np.arange(0, 392, 49), data['held'][::4]]]
    de, dg = shared.correction(x); h = 2e-5; fd_max = 0.
    for atom in range(x.shape[1]):
        for axis in range(3):
            plus = x.copy(); minus = x.copy(); plus[:, atom, axis] += h; minus[:, atom, axis] -= h
            fd = (shared.correction(plus)[0]-shared.correction(minus)[0])/(2*h)*BOHR_ANGSTROM
            fd_max = max(fd_max, float(abs(fd-dg[:, atom, axis]).max()))
    replay = ScanCompletedPairInteraction.from_dict(json.loads(target.read_text()))
    roundtrip = float(abs(replay.parent.pair.correction(x)[0]-de).max())
    checks = dict(core_max=core_max, boundary_second_jet_max=boundary_max,
                  cartesian_fd_max=fd_max, roundtrip_max=roundtrip,
                  passed=bool(core_max == 0. and boundary_max < 1e-10 and fd_max < 1e-7 and roundtrip == 0.))
    atomic_json_write(output/'checks.json', checks, allow_nan=False)
    atomic_json_write(output/'construction.json', dict(host=host,
        authorization='User approved only the exterior quintic C2 continuation, 2026-12-11',
        previous_baseline_sha256=sha256_file(previous), observations_sha256=sha256_file(source/'fit_root_followed/endpoints.npz'),
        model_sha256=sha256_file(target), unchanged_curves_and_metric=True, new_qm_points=0,
        continuation='boundary value, first and second radial derivatives to zero jet at the fixed exterior edge'), allow_nan=False)
    print(json.dumps(checks), flush=True)
    if not checks['passed']: raise ValueError('C2 continuation verification failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'source', 'output'): p.add_argument(name, type=Path)
    a = p.parse_args(); run(*(getattr(a, n).resolve() for n in ('previous', 'source', 'output')))
