"""Check Cartesian Hessian packet precision against energy-only pair quartics."""
import json
import numpy as np
from validate_energy_quartics import (
    REPORT, MASSES, FormaldehydeSurface, modes, saddle_definition,
    FieldProvider, arrays,
)


def run():
    pes = FormaldehydeSurface()
    previous = json.loads((REPORT / 'h2co_elimination_validation.json').read_text())
    xyz = np.array(previous['saddle']['xyz_A'])
    freq, vectors = modes(pes, xyz, MASSES)
    definition = saddle_definition(xyz)
    energy_record = json.loads((REPORT / 'energy_semidiagonal_validation.json').read_text())
    output = dict(schema='matrix.energy_quartic.reference_checks.v1', charts={},
                  energy_steps=[.12, .18], hessian_scan_steps=[.06, .09, .12])
    for kind in ['cartesian', 'internal']:
        record = energy_record['charts'][kind]
        energy_values = np.array(record['comparisons'][-1]['pair_values_cm'])
        pairs = record['pairs']
        output['charts'][kind] = {}
        for cart_step in [.004, .008]:
            provider = FieldProvider(pes, xyz, freq, vectors, kind, definition)
            provider.cartesian_hessian_step = cart_step
            scans = [arrays(provider.acquire(np.zeros(6), step, primary=range(1, 6)))
                     for step in [.06, .09, .12]]
            values = []
            for (first, second), (ha, hb) in zip(zip(scans, scans[1:]), [(.06, .09), (.09, .12)]):
                quartic = (hb**2 * first[1] - ha**2 * second[1]) / (hb**2 - ha**2)
                values.append(np.array([quartic[a, a, b, b] for a, b in pairs]))
            errors = [float(max(abs(v - energy_values))) for v in values]
            output['charts'][kind][str(cart_step)] = dict(
                pair_values_cm=[v.tolist() for v in values],
                maximum_difference_from_energy_cm=errors,
                independent_scan_difference_cm=float(max(abs(values[0] - values[1]))),
            )
            print(kind, cart_step, errors, flush=True)
    (REPORT / 'energy_quartic_reference_checks.json').write_text(json.dumps(output, indent=2) + '\n')
    return output


if __name__ == '__main__':
    run()
