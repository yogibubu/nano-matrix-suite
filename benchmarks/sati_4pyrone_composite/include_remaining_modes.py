#!/usr/bin/env python3
"""Prepare every core-plus-one mixed field and solve confining 1D controls.

All numerical work runs on Oracle. These are inclusion prerequisites, not
total rates: a frozen-transverse fundamental does not qualify a coupled mode.
"""
import hashlib
import json
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS
from run_wang_landau_fgr import json_safe
from matrix_trinity.vibronic_active_audit import (
    audit_active_polynomial, harmonic_basis_count_enclosure,
    quartic_descent_witness, restrict_modal_field,
)
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import solve_quartic_variational, _confinement

if socket.gethostname().split('.')[0] != 'oracle':
    raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
out = RESULTS/'remaining_mode_inclusion.json'
if out.exists():
    raise FileExistsError(out)
blocks = RESULTS/'remaining_mode_blocks'
blocks.mkdir(exist_ok=False)
start = time.monotonic()
inventory = json.loads((RESULTS/'mode_role_diagnostics.json').read_text())
report = dict(schema='matrix.sati.remaining_mode_inclusion.v1',
    execution_host=socket.gethostname(), memory_limit_bytes=128*1024**3,
    status='running', new_electronic_calculations=False, surfaces=[],
    full_molecular_rate_qualified=False,
    rate_computed_for_new_blocks=False,
    restriction='Frozen omitted coordinates; all retained mixed terms included',
    ranking='Canonical coefficient norm in a fixed dimensionless frame; not a rate error bound')

def save():
    report['elapsed_seconds'] = time.monotonic()-start
    out.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')

with threadpool_limits(limits=4, user_api='blas'):
    for surface, name, core in (
        ('S0', 's0_positive_source_full_rev_field.npz', [19,20,22,23]),
        ('T1', 't1_all_source_real_full_rev_field.npz', [10,19,20,23]),
    ):
        source = RESULTS/name
        with np.load(source, allow_pickle=False) as d:
            field = SAMVPT2Field(**{k: d[k].item() if d[k].ndim == 0 else d[k] for k in d.files})
        audit = audit_active_polynomial(field, np.asarray(core)-1)
        ranking = {r['mode']+1:r['coefficient_l2_cm'] for r in audit['omitted_mode_coupling_ranking']}
        motion = next(s for s in inventory['surfaces'] if s['surface']==surface)['modes']
        item = dict(surface=surface, core_modes_1based=core, field_file=name,
            field_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            full_field_audit=audit, modes=[], core_plus_one_blocks=[])
        report['surfaces'].append(item)
        for row in motion:
            mode = row['mode_1based']; one = restrict_modal_field(field, np.array([mode-1]))
            record = dict(mode_1based=mode, harmonic_frequency_cm=float(one.frequencies_cm[0]),
                out_of_plane=row['out_of_plane_mass_weighted_fraction']>.99,
                already_in_core=mode in core,
                mixed_coefficient_score_cm=ranking.get(mode),
                cubic_derivative_cm=float(one.cubic_cm[0,0,0]),
                quartic_derivative_cm=float(one.quartic_cm[0,0,0,0]),
                one_dimensional_runs=[], frozen_transverse=True)
            if record['quartic_derivative_cm'] > 0:
                for cutoff in (48,96,192):
                    state = solve_quartic_variational(one, maximum_total_quanta=cutoff,
                        level_count=3, maximum_states=200, maximum_dense_bytes=128*1024**2,
                        real_arithmetic=True, workers=4)
                    record['one_dimensional_runs'].append(dict(cutoff=cutoff,
                        fundamental_cm=float(state.energies_cm[1]-state.energies_cm[0]),
                        ground_energy_cm=float(state.energies_cm[0]),
                        maximum_residual_cm=float(max(state.diagnostics['residual_norms_cm'])),
                        maximum_boundary_probability=float(max(state.diagnostics['boundary_probabilities']))))
                runs=record['one_dimensional_runs']
                record['last_fundamental_change_cm']=abs(runs[-1]['fundamental_cm']-runs[-2]['fundamental_cm'])
                record['one_dimensional_numerical_controls_passed']=bool(
                    record['last_fundamental_change_cm']<1e-3
                    and runs[-1]['maximum_residual_cm']<1e-5
                    and runs[-1]['maximum_boundary_probability']<1e-8)
            else:
                record['one_dimensional_numerical_controls_passed']=False
                record['not_solved_reason']='No positive confining quartic; requires explicit local-state definition'
            item['modes'].append(record)
            if mode not in core:
                active=sorted(core+[mode]); block=restrict_modal_field(field,np.asarray(active)-1)
                path=blocks/f'{surface.lower()}_core_plus_{mode:02d}.npz'
                np.savez_compressed(path,frequencies_cm=block.frequencies_cm,
                    cubic_cm=block.cubic_cm,quartic_cm=block.quartic_cm,
                    constant_shift_cm=block.constant_shift_cm,
                    quartic_coverage=np.array(block.quartic_coverage),
                    active_modes_1based=np.asarray(active))
                try:
                    certificate=_confinement(block)
                    confinement=dict(certified=True,certificate=certificate)
                except ValueError:
                    confinement=dict(certified=False,
                        descent=quartic_descent_witness(block, random_starts=0, maximum_iterations=80))
                item['core_plus_one_blocks'].append(dict(added_mode_1based=mode,
                    active_modes_1based=active, field_file=str(path.relative_to(RESULTS)),
                    field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    confinement=confinement,
                    basis_count_42k=harmonic_basis_count_enclosure(block.frequencies_cm,42000.)))
            save()
        item['mixed_coupling_order_1based']=[r['mode']+1 for r in audit['omitted_mode_coupling_ranking']]
        print(surface,'ranking',item['mixed_coupling_order_1based'],flush=True)
        print(surface,'certified blocks',[b['added_mode_1based'] for b in item['core_plus_one_blocks'] if b['confinement']['certified']],flush=True)
    report['status']='All 54 mode controls and 46 mixed core-plus-one fields complete; coupled rates pending'
    save()
print(out,flush=True)
