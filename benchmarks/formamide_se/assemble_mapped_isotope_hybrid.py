"""Convergence-qualified isotope tensors and matched full-minus-reduced VPT2."""
import hashlib
import json
import os
import numpy as np
from fit_three_hydrogen_surface import ROOT, BASE, save

LABELS = ('parent','13C','15N','D_syn','D_anti')


def limit(a, b, i, j):
    return (j*j*np.asarray(b)-i*i*np.asarray(a))/(j*j-i*i)


def fourth_order_limit(a,b,c):
    """Remove h^2 and h^4 terms at spacings proportional to 1/2,1/3,1/4."""
    coarse=limit(a,b,2,3);fine=limit(b,c,3,4)
    return fine+(fine-coarse)/3


def main():
    if os.uname().nodename != 'Mac.homenet.telecomitalia.it' and 'oracle' not in os.uname().nodename:
        raise RuntimeError('Remote numerical assembly only')
    out = BASE/os.environ.get('FAM_ASSEMBLY_ROOT','mapped_isotopes')
    adiabatic = os.environ.get('FAM_ASSEMBLY_ADIABATIC') == '1'
    order=int(os.environ.get('FAM_ASSEMBLY_RICHARDSON_ORDER','2'))
    if order not in (2,4):raise ValueError('Richardson order must be 2 or 4')
    grids=[('Sbig',2),('Sbig',3),('Sbig',4),('Ssmall',3),('Ssmall',4)]
    if order==4:grids.append(('Ssmall',2))
    pending, data = [], {}
    for label in LABELS:
        data[label] = {}
        for tag,k in grids:
            name=f'{tag}_k{k}'
            folder=out/label/name
            if not (folder/'status.json').exists():
                pending.append(dict(label=label,case=name,stage='not_started'))
                continue
            status=json.loads((folder/'status.json').read_text())
            if status['stage'] != 'diagnostic_complete':
                pending.append(dict(label=label,case=name,stage=status['stage']))
                continue
            rows=json.loads((folder/'results.json').read_text())
            data[label][name]=dict(rows=rows,provenance=json.loads((folder/'provenance.json').read_text()))
    if pending:
        save(out/'assembly_status.json',dict(stage='pending',pending=pending))
        print(json.dumps(pending),flush=True)
        return
    counterpath=BASE/('adiabatic_3D/matched_counterterms/results.json' if adiabatic else 'matched_counterterms_3D/results.json')
    counters=json.loads(counterpath.read_text())
    source_hash=hashlib.sha256((BASE/'analytic_fit_lowenergy/selected_potential.json').read_bytes()).hexdigest()
    reports={}
    tensors=out/'hybrid_tensors'
    tensors.mkdir(exist_ok=True)
    for label,cases in data.items():
        high={name:next(r for r in c['rows'] if r['retained_states']==120) for name,c in cases.items()}
        low={name:next(r for r in c['rows'] if r['retained_states']==80) for name,c in cases.items()}
        if any(c['provenance']['potential_sha256']!=source_hash for c in cases.values()):
            raise RuntimeError('Changed BO source between isotope cases')
        if adiabatic:
            bathhash=hashlib.sha256((BASE/'adiabatic_3D/bath_model.json').read_bytes()).hexdigest()
            if any(c['provenance'].get('bath_model_sha256')!=bathhash for c in cases.values()):
                raise RuntimeError('Changed mean-response path between isotope cases')
            if any('paired_replacement_tensor_MHz' not in row for c in cases.values() for row in c['rows']):
                raise RuntimeError('Missing paired mixed-rotation replacement')
        field=ROOT/'isotope_fields/transformed'/f'{label}.npz'
        if hashlib.sha256(field.read_bytes()).hexdigest()!=counters[label]['source_field_sha256']:
            raise RuntimeError('The full transformed isotope field changed')
        tensor=lambda name:np.array(high[name]['rotational_tensor_MHz'])
        L23=limit(tensor('Sbig_k2'),tensor('Sbig_k3'),2,3)
        L34=limit(tensor('Sbig_k3'),tensor('Sbig_k4'),3,4)
        S34=limit(tensor('Ssmall_k3'),tensor('Ssmall_k4'),3,4)
        preceding_mesh_change=float(np.max(abs(L34-L23)))
        if order==4:
            L4=fourth_order_limit(tensor('Sbig_k2'),tensor('Sbig_k3'),tensor('Sbig_k4'))
            S4=fourth_order_limit(tensor('Ssmall_k2'),tensor('Ssmall_k3'),tensor('Ssmall_k4'))
            mesh=max(float(np.max(abs(L4-L34))),float(np.max(abs(S4-S34))))
            L34,S34=L4,S4
        else:mesh=preceding_mesh_change
        domain=float(np.max(abs(L34-S34)))
        truncation=max(float(np.max(abs(np.array(high[n]['rotational_tensor_MHz'])-low[n]['rotational_tensor_MHz']))) for n in high)
        qualified=max(mesh,domain,truncation)<.01
        source=np.load(ROOT/f'mixed_rotation_inputs/2D_{label}.npz')
        archived_rotation=source['principal_to_chart_rotation']
        Be=np.array(high['Sbig_k4']['equilibrium_tensor_MHz'])
        ref=source['reference_A']
        # The archived principal frame was built from rounded Gaussian
        # coordinates. Use the exact common reference inertia for transport,
        # retaining the archived axis signs and rejecting a different frame.
        eigenvalues,axes=np.linalg.eigh(Be);axes=axes[:,::-1]
        for axis in range(3):
            if np.dot(axes[:,axis],archived_rotation.T[:,axis])<0:axes[:,axis]*=-1
        R=axes.T
        if np.max(abs(R-archived_rotation))>1e-6 or np.linalg.det(R)<0:
            raise RuntimeError('Archived VPT2 axes differ from the shared reference frame')
        archived_frame_error=float(np.max(abs(archived_rotation.T@np.diag(np.linalg.eigvalsh(Be)[::-1])@archived_rotation-Be)))
        frame_error=float(np.max(abs(R.T@np.diag(np.linalg.eigvalsh(Be)[::-1])@R-Be)))
        if frame_error>1e-5:
            raise RuntimeError('VPT2 principal axes do not reconstruct the shared reference inertia')
        full=np.array(counters[label]['full_molecular_VPT2_MHz'])
        reduced=np.array(counters[label]['model_VPT2_MHz'])
        if not np.allclose(full, source['full_VPT2_MHz'], atol=1e-8, rtol=0):
            raise RuntimeError('Archived full VPT2 and the matched counterterm source disagree')
        remaining=R.T@np.diag(full-reduced)@R
        correction=L34-Be+remaining
        hybrid=L34+remaining
        delta=np.linalg.eigvalsh(hybrid)[::-1]-np.linalg.eigvalsh(Be)[::-1]
        np.savez_compressed(tensors/f'3D_{label}.npz',reference_A=ref,masses_amu=source['masses_amu'],
            equilibrium_tensor_MHz=Be,correction_tensor_MHz=correction,
            isolated_DVR_tensor_MHz=L34,remaining_full_minus_reduced_VPT2_tensor_MHz=remaining,
            DeltaVib_MHz=delta,numerically_qualified=qualified)
        reports[label]=dict(numerical_controls_passed=qualified,
            preceding_pairwise_h2_limit_change_MHz=preceding_mesh_change,
            maximum_mesh_extrapolation_change_MHz=mesh,maximum_domain_change_MHz=domain,
            maximum_state80_to120_change_MHz=truncation,
            source_axis_reconstruction_error_MHz=frame_error,
            archived_axis_reconstruction_error_MHz=archived_frame_error,
            full_VPT2_MHz=full.tolist(),matched_reduced_VPT2_MHz=reduced.tolist(),
            isolated_DVR_minus_Be_MHz=(np.linalg.eigvalsh(L34)[::-1]-np.linalg.eigvalsh(Be)[::-1]).tolist(),
            hybrid_DeltaVib_MHz=delta.tolist(),
            outside_source_hull_probability=high['Sbig_k4']['outside_source_hull_probability'],
            source_field_modes_retained=12,source_field_exclusions=[],
            field_sha256=hashlib.sha256(field.read_bytes()).hexdigest())
        if label=='parent' and not adiabatic:
            old=json.loads((BASE/'mapped_NH2/Sbig_k4/results.json').read_text())[-1]
            reports[label]['isolated_second_order_minus_finite_J1_ABC_MHz']=(np.array(high['Sbig_k4']['isolated_band_ABC_MHz'])-old['effective_ABC_MHz']).tolist()
    passed=all(r['numerical_controls_passed'] for r in reports.values())
    report=dict(rows=reports,numerical_controls_passed=passed,numerical_threshold_MHz=.01,
        formula=('Full VPT2 - matched mean-response 3D BO VPT2 + isotope-specific VAD DVR + paired mixed DVR - matching mixed harmonic' if adiabatic else 'Full molecular VPT2 - matched frozen-nine-mode-bath 3D VPT2 + isotope-specific 3D DVR'),
        tensor_definition='Isolated nondegenerate ground band, second rotational order; full-minus-reduced VPT2 diagonal transported from equilibrium principal axes',
        richardson_order=order,
        grid_limit=('Three meshes per domain; h^2 and h^4 removed algebraically. Last h^2-to-h^4 change, second-domain limit, and state truncation retained as observed controls' if order==4 else 'Pairwise h^2 extrapolation on fixed smooth domain; second domain and preceding grid pair retained as diagnostics'),
        new_QM_jobs=0,empirical_rotational_offsets=False,accepted_as_final_SE=False,
        model_scope=('Analytic nine-mode mean response and isotope ZPE, fixed-origin quadratic-bath paired rotational correction; no variable-fiber derivative metric or higher bath anharmonicity' if adiabatic else 'Frozen nine-mode bath DVR, full molecular VPT2 retains cross terms; no variational even-bath-sector dressing beyond that perturbative remainder'),
        uncertainty_scope='Observed mesh/domain/state variations; not statistical error bars. Analytic potential continuation sensitivity is reported separately.')
    save(out/'hybrid_assembly.json',report)
    save(out/'assembly_status.json',dict(stage='complete',numerical_controls_passed=passed))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
