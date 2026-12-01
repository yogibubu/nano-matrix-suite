"""Small synthetic illustration of coarse assignment and progressive refinement.

Run with the installed matrix packages. No experimental dataset or QC job is
used; the generated reference spectrum has exactly the declared Hamiltonian.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from matrix_rovib import (
    LAMRotationSurface, build_assignment_exploration, exploration_catalog,
    run_assignment_workflow, write_lam_rotation_surface,
)


def run(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    q = np.arange(9) * 2 * np.pi / 9
    surface = LAMRotationSurface(
        coordinates=(q,), potential_MHz=600*(1-np.cos(q)),
        F_MHz=np.full((9,1,1),5000.), rho=np.zeros((9,3,1)),
        R_MHz=np.broadcast_to(np.diag([1000.,700.,500.]),(9,3,3)),
        periodic=(True,), dipole_au=np.broadcast_to([1.,.7,.3],(9,3)),
        quartic_distortion_MHz=np.broadcast_to([.001,.0002,.0003,.0001,.00005],(9,5)),
    )
    truth = replace(surface, R_MHz=surface.R_MHz+np.diag([.5,.2,0.]))
    _, reference = exploration_catalog(build_assignment_exploration(truth,rotational_order=4),
        j_values=range(4), lam_states=1, prediction_uncertainty_MHz=5.)
    peaks = [dict(id=f'p{i}', frequency_MHz=row['frequency_MHz'],uncertainty_MHz=.02)
             for i,row in enumerate(reference) if row['relative_intensity']>.05]
    configuration = dict(schema='matrix.lock.assignment_workflow.v1',
        exploration=dict(j_values=list(range(4)),lam_states=1,rotational_order=2,
                         prediction_uncertainty_MHz=5.),
        peaks=peaks, search=dict(minimum_family_lines=2),
        fit_request=dict(schema='matrix.lock.lam_spectral_fit.v1',
            variables=[dict(name='A_shift',path='R.offset.0.0',initial=0.,scale=1.),
                       dict(name='B_shift',path='R.offset.1.1',initial=0.,scale=1.)],
            options=dict(jacobian_scheme='analytic',convergence=dict(mode='statistical'))),
        stages=[dict(name='rotation-A',active_paths=['R.offset.0.0'],lam_states=1,max_nfev=15),
                dict(name='rotation-AB',active_paths=['R.offset.0.0','R.offset.1.1'],
                     lam_states=3,max_nfev=15)],
    )
    write_lam_rotation_surface(out/'surface.npz',surface)
    (out/'configuration.json').write_text(json.dumps(configuration,indent=2)+'\n')
    start=time.monotonic(); result=run_assignment_workflow(surface,configuration)
    elapsed=time.monotonic()-start
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    counts={}
    for row in result['assignments']['rows']:
        counts[row['status']]=counts.get(row['status'],0)+1
    expected={f'p{i}':row['id'] for i,row in enumerate(reference)}
    accepted=[r for r in result['assignments']['rows'] if r['status']=='accepted']
    initial_rms=float(np.sqrt(np.mean([(r['peak']['frequency_MHz']-r['transition']['frequency_MHz'])**2
                                      for r in accepted]))) if accepted else None
    def overlap_summary(report):
        return {k:report[k] for k in ('minimum_principal_overlap','minimum_state_overlap') if k in report}
    summary=dict(schema='matrix.lock.synthetic_initial_assignment_example.v1',
        synthetic=True,experimental_validation=False,
        inputs=dict(rotational_constants_MHz=[1000.,700.,500.],
            reference_constants_MHz=[1000.5,700.2,500.], J_max=3,
            torsional_grid_points=9,potential='600*(1-cos(q)) MHz',F_MHz=5000.,rho=0.,
            dipole_au=[1.,.7,.3],experimental_sigma_MHz=.02,
            quartic_S_MHz=[.001,.0002,.0003,.0001,.00005],
            matching_model_sigma_MHz=5.,relative_intensity_threshold=.05),
        peak_count=len(peaks),catalogue_count=len(result['catalogue']),assignment_status_counts=counts,
        accepted_correct_count=sum(r['catalogue_id']==expected[r['peak']['id']] for r in accepted),
        initial_assigned_rms_MHz=initial_rms,
        combination_differences=result['assignments']['network'],
        refinement_status=result['refinement']['status'],
        recovered_shifts_MHz=result['refinement']['last_accepted_values'],
        stages=[dict(name=s['name'],lam_states=s['lam_states'],status=s['status'],
                     rms_MHz=s.get('fit',{}).get('metrics',{}).get('rms_residual_MHz'),
                     rank=s.get('fit',{}).get('rank'),
                     optimizer_state=s.get('fit',{}).get('optimizer_state'),
                     handoff=overlap_summary(s['handoff']['diagnostic']),
                     postfit_handoff=overlap_summary(s.get('postfit_handoff',{}).get('diagnostic',{})))
                for s in result['refinement']['stages']],elapsed_seconds=elapsed,
        scope='deterministic algorithm illustration with known ground truth; not molecular predictive accuracy')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        summary=run(args.out)
    print(json.dumps(summary,indent=2))
    return 0 if summary['refinement_status']=='completed' else 2


if __name__=='__main__':
    raise SystemExit(main())
