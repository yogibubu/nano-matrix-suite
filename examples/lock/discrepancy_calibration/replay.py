"""Replay saved discrepancy calibration without a molecular Hamiltonian fit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matrix_rovib import spectral_discrepancy_intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as data:
        report = spectral_discrepancy_intervals(
            data['features'], data['residuals'], data['known_covariance'],
            data['predictions'], training_indices=data['training'],
            calibration_indices=data['calibration'], validation_indices=data['validation'],
            block_keys=data['block_keys'], groups=data['groups'],
            feature_names=data['feature_names'].tolist(), confidence=0.95,
            validation_status='retrospective',
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
