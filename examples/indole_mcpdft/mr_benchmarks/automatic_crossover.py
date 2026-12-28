"""Apply the experimental occupation-only MC 20/30 crossover.

No energy targets are read during application. Dstar is nevertheless an
indole calibration anchor, so target-free application is not nonempirical
calibration or independent validation. One b is shared by the state ensemble.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from natural_static_measure import indices


def determine(states, calibration):
    assert calibration['descriptor'] == 'I_ND'
    assert calibration['law'] == 'saturating_power_20_30'
    anchor = float(calibration['Dstar'])
    power = float(calibration['power'])
    assert np.isfinite(anchor) and anchor > 0
    assert np.isfinite(power) and power > 0
    values = []
    for state in states:
        occupations = state['spin_natural_occupations']
        assert len(occupations) == 2
        index = indices([np.diag(np.asarray(spin, dtype=float)) for spin in occupations])
        weight = float(state['weight'])
        assert np.isfinite(weight) and weight >= 0
        values.append(dict(name=state['name'], I_ND=index['I_ND'], weight=weight))
    total = sum(v['weight'] for v in values)
    assert total > 0
    descriptor = sum(v['weight']*v['I_ND'] for v in values)/total
    b = .20+.10*min(1., (descriptor/anchor)**power)
    return dict(common_coefficient=True, ensemble_mean_I_ND=descriptor, CAS_antiparallel=b,
                HF_exchange=.20, CAS_parallel=.20, on_top_exchange=.80,
                on_top_parallel=.80, on_top_antiparallel=1-b, states=values,
                reference_energies_used_at_application=False, calibration_status=calibration['status'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('occupations', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.occupations.read_text())
    calibration = json.loads(args.calibration.read_text())
    value = determine(data['states'], calibration)
    args.output.write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
