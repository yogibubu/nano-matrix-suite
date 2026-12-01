#!/usr/bin/env python3
"""Freeze a prospective transition set beyond the observed J range, without refitting."""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import read_lam_rotation_surface,solve_lam_rotation
from matrix_rovib.lam_fit import track_lam_rotation_states
from matrix_rovib.native_rotor import dipole_transition_matrix


def unit_axis_amplitudes(lower_vectors,upper_vectors,nlam,jl,ju,axis,representation):
    """Contract a constant unit dipole without constructing a Kronecker matrix."""
    vl=lower_vectors.reshape(nlam,2*jl+1,-1)
    vu=upper_vectors.reshape(nlam,2*ju+1,-1)
    rot=dipole_transition_matrix(jl,ju,axis,representation)
    return np.einsum('ari,rs,asj->ij',vl.conj(),rot,vu,optimize=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('surface','request','checkpoint','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--j-count',type=int,default=4);p.add_argument('--per-j',type=int,default=20)
    p.add_argument('--expanded-states',type=int,default=481);p.add_argument('--axis',choices=('a','b','c'),default='a')
    a=p.parse_args()
    if a.output.exists():raise ValueError('frozen predictions must not be overwritten')
    request=json.loads(a.request.read_text());cp=json.loads(a.checkpoint.read_text());surface=read_lam_rotation_surface(a.surface)
    if a.j_count<1 or a.per_j<1:raise ValueError('positive J count and selection count required')
    if not all(v['path'].startswith('operator.') for v in request['variables']):raise ValueError('this utility requires a frozen affine-operator model')
    source={k:dict(path=str(getattr(a,k)),sha256=hashlib.sha256(getattr(a,k).read_bytes()).hexdigest()) for k in ('surface','request','checkpoint')}
    source['known_observations_sha256']=hashlib.sha256(json.dumps(request['observations'],sort_keys=True).encode()).hexdigest()
    values={v['path']:v['value'] for v in cp['variables']}
    parameters={v['path'][9:]:values[v['path']]*v.get('multiplier',1.) for v in request['variables']}
    last_observed=max(o[side]['J'] for o in cp['observations'] for side in ('lower','upper'))
    jvalues=tuple(range(last_observed,last_observed+a.j_count+1));nlam=cp['lam_states'];started=time.perf_counter()
    common=dict(j_values=jvalues,operator_manifest=request['operator_manifest'],operator_parameters_MHz=parameters,
                level_count=request.get('levels_per_j'),workers=4)
    with threadpool_limits(limits=1):
        result=solve_lam_rotation(surface,lam_state_count=nlam,**common)
        rows=[]
        for jl in jvalues[:-1]:
            ju=jl+1;lower,upper=result.blocks[jl],result.blocks[ju]
            # Contract retained vectors directly: no dense Kronecker dipole matrix.
            amp=unit_axis_amplitudes(lower.vectors,upper.vectors,nlam,jl,ju,a.axis,result.representation)
            strengths=abs(amp)**2;candidates=[]
            for i,j in np.ndindex(strengths.shape):
                lo,up=lower.levels[i],upper.levels[j]
                if lo.symmetry_sector!=up.symmetry_sector or lo.torsional_state or up.torsional_state:continue
                frequency=float(upper.energies_MHz[j]-lower.energies_MHz[i])
                if frequency<=0 or strengths[i,j]<1.e-10:continue
                candidates.append(dict(lower=asdict(lo),upper=asdict(up),calculated_MHz=frequency,
                    unit_axis_line_strength=float(strengths[i,j]),observed_MHz=None))
            candidates.sort(key=lambda r:-r['unit_axis_line_strength']);rows.extend(candidates[:a.per_j])
        enlarged=solve_lam_rotation(surface,lam_state_count=a.expanded_states,**common)
        indices={J:sorted({row[side]['index'] for row in rows for side in ('lower','upper') if row[side]['J']==J}) for J in jvalues}
        mapping,diagnostic=track_lam_rotation_states(result,enlarged,diagnostic_indices=indices)
        for i,row in enumerate(rows):
            lo,up=row['lower'],row['upper'];refined=float(enlarged.blocks[up['J']].energies_MHz[mapping[up['J']][up['index']]]-enlarged.blocks[lo['J']].energies_MHz[mapping[lo['J']][lo['index']]])
            row.update(prediction_id=f'PROSPECTIVE-{i+1:04d}',expanded_basis_MHz=refined,
                       basis_change_Hz=1.e6*(refined-row['calculated_MHz']))
    report=dict(schema='matrix.lock.frozen_prospective_predictions.v1',source=source,
        validation_completed=False,status='predictions_frozen_awaiting_new_measurements',last_observed_J=last_observed,
        future_upper_J=list(jvalues[1:]),basis=dict(states=nlam,expanded_states=a.expanded_states,k_contraction=None,
        maximum_change_Hz=max(abs(r['basis_change_Hz']) for r in rows),tracking=diagnostic),
        selection=dict(per_J=a.per_j,criterion='Largest unit-axis reduced strengths within ground-torsional, symmetry-preserving R branches.',dipole_axis=a.axis,
                       scope='Unit-axis strengths select candidates, not absolute intensities. Native indices and parent labels belong to the frozen model.'),
        acceptance_protocol=dict(model_and_parameters_frozen=True,training_and_development_data_ineligible=True,
            eligibility='New independently assigned transitions with upper J above the complete development range, not reused frequencies or simulated observations.',
            before_unblinding='Archive model/data/prediction hashes and predeclare experimental assignments and uncertainties without refitting.',
            evaluation='Report every eligible residual, measurement- and prediction-uncertainty coverage separately, symmetry/J strata, and all missing or ambiguous assignments; no post-hoc line removal.',
            limitation='No prospective experimental accuracy or coverage can be claimed before new measured frequencies are supplied.'),
        predictions=rows,wall_seconds=time.perf_counter()-started)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(count=len(rows),basis=report['basis'],status=report['status']),indent=2))


if __name__=='__main__':main()
