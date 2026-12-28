"""Replay the unchanged molecular validator on the coverage-extended PES."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(previous, completed, extension, output):
    host_identity()
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_core import atomic_json_write
    old = PairResidualInteraction.from_dict(json.loads((completed/'selected_parent.json').read_text()))
    new = PairResidualInteraction.from_dict(json.loads((extension/'extended_parent.json').read_text()))
    request = json.loads((extension/'request.json').read_text())
    if old.pair.to_dict() != new.pair.to_dict() or old.chart != new.chart:
        raise ValueError('physical baseline or chart changed')
    if not np.array_equal(old.residual.surface.centers, new.residual.surface.centers):
        raise ValueError('local centers changed')
    np.testing.assert_array_equal(new.residual.surface.widths,
                                  old.residual.surface.widths*request['width_factor'])
    if len(old.residual.surface.patches) != len(new.residual.surface.patches):
        raise ValueError('patch count changed')
    for a, b in zip(old.residual.surface.patches, new.residual.surface.patches):
        if (not np.array_equal(a.lengths, b.lengths) or a.kernel_kind != b.kernel_kind
                or a.regularization != b.regularization):
            raise ValueError('local kernel, lengths or regularization changed')
    output.mkdir(parents=True, exist_ok=True)
    # The validator's native empty scan wrapper changes no energy or gradient.
    final = output/'pair_residual_scan_monotone'; final.mkdir(exist_ok=True)
    atomic_json_write(final/'model.json', ScanCompletedPairInteraction(new, ()).to_dict(), allow_nan=False)
    runtime = Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (output/'pair_runtime').exists():
        (output/'pair_runtime').symlink_to(runtime)
    reference = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for name in ('correct_pair_residual.py', 'complete_pair_scans.py', 'validate_corrected_pair.py'):
        shutil.copyfile(reference/name, output/name)
    data = np.load(previous/'data/h2s_oh/with_fixed_radial_scans/fit_root_followed/endpoints.npz')
    obs = output/'independent_capture'; obs.mkdir(exist_ok=True)
    np.savez_compressed(obs/'qm_observations.npz', xyz_angstrom=data['xyz'], frames=data['frames'],
        observations=np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0])),
        held=data['held'], ids=data['ids'])
    with (output/'validator.log').open('w') as log:
        code = subprocess.run([sys.executable, str(output/'validate_corrected_pair.py')],
            cwd=output, stdout=log, stderr=subprocess.STDOUT).returncode
    atomic_json_write(output/'invariants.json', dict(physical_mean_unchanged=True, centers_unchanged=True,
        kernel_lengths_regularization_unchanged=True, energy_gradient_preserving_empty_scan_wrapper=True,
        unchanged_validator_exit_code=code, parent_potential_id=new.potential_id), allow_nan=False)
    print(json.dumps(dict(validation_exit_code=code, report=str(final/'validation.json'))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'completed', 'extension', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ('previous', 'completed', 'extension', 'output')))
