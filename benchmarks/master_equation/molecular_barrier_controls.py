"""Stanton electronic barrier controls for the acquired molecular models.

Keep force fields, populations, masses and source points fixed. Electronic
origins include the printed DBOC/scalar terms and the published 1.55 kJ/mol
adjustment. The OH spin-orbit contribution belongs to the reactant origin;
no published ZPE is substituted for the acquired molecular field.
"""
from pathlib import Path
from dataclasses import replace
import hashlib
import json
import os
import math

HARTREE_TO_KJ_MOL = 2625.4996394799
HARTREE_TO_CM = 219474.6313705
CM_TO_KJ_MOL = HARTREE_TO_KJ_MOL / HARTREE_TO_CM
SCENARIO = 'Stanton_adjusted'


def reference():
    source=os.environ.get('MATRIX_BARRIER_REFERENCE_JSON')
    if source:
        path=Path(source).resolve();raw=path.read_bytes();value=json.loads(raw)
        if value.get('schema')!='matrix.kinetics.fixed_barrier_reference.v1':
            raise ValueError('typed fixed electronic barrier reference required')
        barriers=value.get('spin_free_adjusted_barriers_kj_mol',{})
        if set(barriers)!={'CH','OH'} or any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in barriers.values()):
            raise ValueError('finite CH and OH spin-free barriers required')
        if value.get('published_ZPE_used') is not False or value.get('empirical_increase_kj_mol')!=0.:
            raise ValueError('fixed composite reference must exclude published ZPE and empirical shifts')
        if value.get('OH_ground_SO_shift_kj_mol')!=-.460:
            raise ValueError('archived reactant measure requires its unchanged OH spin-orbit origin')
        return dict(value,reference_source_sha256=hashlib.sha256(raw).hexdigest())
    components = {
        'CH': dict(SCF=74.992, CCSD_T=-69.431, CCSDT=-.873,
                   CCSDT_Q=-.633, core=.002, DBOC=.070, scalar=.063),
        'OH': dict(SCF=114.265, CCSD_T=-96.614, CCSDT=-.915,
                   CCSDT_Q=-1.443, core=-.010, DBOC=.294, scalar=-.076),
    }
    return dict(
        doi='10.1063/1.5081827',
        source='https://par.nsf.gov/servlets/purl/10118540',
        tables='Table I (components), Section IV (empirical adjustment)',
        components_kj_mol=components,
        empirical_increase_kj_mol=1.55,
        spin_free_adjusted_barriers_kj_mol={
            channel: sum(values.values()) + 1.55
            for channel, values in components.items()
        },
        OH_ground_SO_shift_kj_mol=-.460,
        published_ZPE_used=False,
    )


def adjusted_CH_context(job, context):
    """Recompute the acquired C-H transmissions at the adjusted origin."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from scipy.special import expit
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation

    c = dict(context)
    ref = reference()
    source = float(c['pack']['barrier']['spin_free_barrier_kj_mol'])
    delta_kj = ref['spin_free_adjusted_barriers_kj_mol']['CH'] - source
    delta = delta_kj / CM_TO_KJ_MOL
    c['values'] = c['values'] + delta
    c['A'] = c['A'] + delta
    c['path'] = replace(c['path'], adiabatic_potential_cm=c['path'].adiabatic_potential_cm + delta)
    # Its absolute ground already contains OH's -0.460 kJ/mol SO origin.
    c['barrier_comparison'] = dict(
        reference=ref, previous_spin_free_barrier_kj_mol=source,
        applied_shift_kj_mol=delta_kj, applied_shift_cm=delta,
        OH_SO_application='already in archived revDSD/OH reactant ground; no additional shift',
        path_policy='constant offset on acquired finite reactive path; same mass and endpoint rule',
    )
    folder = Path(job).parent / 'output/master_equation/CH_stanton_adjusted'
    folder.mkdir(exist_ok=True)
    identity = hashlib.sha256(
        Path(__file__).read_bytes() + c['values'].tobytes() + c['A'].tobytes()
        + c['E'].tobytes() + c['path'].effective_mass_ratio.tobytes()
    ).hexdigest()
    target = folder / 'base_probabilities.npz'
    if target.exists():
        with np.load(target) as saved:
            if str(saved['identity']) != identity:
                raise ValueError('adjusted barrier checkpoint identity changed')
            c['table'] = saved['probabilities']
        return c
    E = c['E']; table = np.zeros_like(c['table'])
    grid = c['grid']; x = c['x']; pure_grid = grid(np.r_[x, 0.], 8)
    for i, A in enumerate(c['A']):
        values = c['values'][:, i]
        floor = max(float(values[0]), float(values[-1]), c['data']['origin'])
        pure = c['probabilities'](pure_grid, PchipInterpolator(x, values)(pure_grid), E, c['scale'])
        pure[E <= floor] = 0.
        table[i, 0] = pure; table[i, 1] = pure
        if c['core_valid'][i]:
            path = replace(c['path'], adiabatic_potential_cm=values)
            core = ActionEquivalentEckartCore(float(A), float(c['B'][i]), float(c['C'][i]))
            joined = SwitchedPathContinuation(path, core)
            gx = grid(np.r_[x, 0., -np.array(joined.windows[0]), joined.windows[1]], 8)
            hybrid = c['probabilities'](gx, joined.potential(gx), E, c['scale'])
            hybrid[E <= floor] = 0.; table[i, 1] = hybrid
            deficit = E-A; disc = c['B'][i]**2 + 4*c['C'][i]*deficit
            action = 2*deficit/(c['B'][i] + np.sqrt(np.maximum(disc, 0.)))
            table[i, 2] = np.where(disc >= 0, expit(2*np.pi*action), 0.)
    temp = target.with_suffix('.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, probabilities=table, identity=identity)
    temp.replace(target)
    (folder/'barrier_reference.json').write_text(json.dumps(c['barrier_comparison'], indent=2)+'\n')
    c['table'] = table
    return c


def OH_barrier_shift(job):
    """Map the PES O-H electronic origin to the same Stanton convention."""
    import numpy as np
    job = Path(job); ref = reference()
    source = np.load(job/'output/anharmonic_fields/R2_TS_1/field.npz')
    reagents = json.loads((job/'output/reactant_asymptote.json').read_text())
    previous = (float(source['electronic_hartree']) - reagents['reference_energy_hartree']) * HARTREE_TO_KJ_MOL
    delta = ref['spin_free_adjusted_barriers_kj_mol']['OH'] - previous
    # Unlike the C-H revDSD reference, the archived PES reagent ground had
    # no OH spin-orbit origin. Account for that reference change exactly once.
    total = delta - ref['OH_ground_SO_shift_kj_mol']
    return dict(
        reference=ref, previous_spin_free_barrier_kj_mol=previous,
        electronic_shift_kj_mol=delta,
        reactant_ground_SO_shift_kj_mol=ref['OH_ground_SO_shift_kj_mol'],
        applied_shift_kj_mol=total, applied_shift_cm=total/CM_TO_KJ_MOL,
        previous_PES_reactant_SO_included=False,
        published_ZPE_used=False,
    )
