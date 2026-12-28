"""Continue the established formamide and methanol window controls on Oracle."""

import argparse
from pathlib import Path
from complete_methanol_comparison import solve_shared_coupled_targets

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('molecule', choices=('formamide', 'methanol'))
kind = parser.parse_args().molecule
if kind == 'formamide':
    root = Path('docs/science/formamide_reduced_20261122/oracle')
    model = root/'shared_gradient_local_LAM_start/coupled_matched'
    source = root/'harmonic_baseline'
    targets = [(0,)*10]+[(i,)+(0,)*9 for i in (1,2,3)]+[(0,)+tuple(int(i==j) for i in range(9)) for j in range(9)]
    options = dict(target_states=targets, number_local_stretches=5)
    previous = model/'shared_Q10_E6000_tracked'
    quanta, ceilings = 10, (6250.,6500.)
else:
    source = Path('docs/science/methanol_reduced_20261123/oracle/xh_local')
    model = source/'shared_gradient_periodic_coupled_matched'
    options = dict(resonance_membership_threshold=.1, resonance_expansion='targeted', promotion_fraction=1.)
    previous = model/'dense_Q6_E6500'
    quanta, ceilings = 7, (6750.,7000.)
for ceiling in ceilings:
    output = model/f'controlled_Q{quanta}_E{ceiling:g}'
    print('CONTROL_BEGIN',kind,ceiling,flush=True)
    d = solve_shared_coupled_targets(source, maximum_total_quanta=quanta, maximum_selected=14000,
        model_directory=model.resolve(), energy_ceiling_cm=ceiling, continuation_directory=previous,
        output_directory=output, **options)
    r = d['history'][-1]
    print('CONTROL_END',kind,ceiling,r['products'],r['frequency_change_cm'],
          r['intensity_relative_change'],r['state_tracking']['unresolved_overlap_labels'],flush=True)
    previous = output
