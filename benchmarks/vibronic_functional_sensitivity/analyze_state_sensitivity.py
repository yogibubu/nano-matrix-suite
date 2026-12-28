"""AO-metric state and periodic-field diagnostics from paired existing checkpoints.

At identical geometries and Gaussian AO bases, recover the common overlap from
complete orbitals using Gaussian's checkpoint owner, then use APOC's transition
fingerprint overlap. No MO-index matching or electronic acquisition is needed.
"""
import argparse,json,hashlib,socket
from pathlib import Path
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_gaussian.scf_checkpoint import overlap_from_complete_orbitals
from matrix_gaussian.electronic import gaussian_state_fingerprint_data,parse_gaussian_electronic_log
from matrix_apoc.transition_tracking import configuration_transition_overlaps
from matrix_architect.fourier_force_fit import fit_fourier_energy_gradient
from matrix_architect.multiminimum import MultiMinimumFourierSurface


def orbitals(path):
    d=_read_fchk_blocks(path);n=int(d['Number of basis functions'])
    C=np.asarray(d['Alpha MO coefficients']).reshape(-1,n).T
    if C.shape!=(n,n):raise ValueError('Complete square restricted orbitals required')
    return d,C


def fingerprints(path,n):
    ids,energies,vectors,representation=gaussian_state_fingerprint_data(path)
    m=int(round(np.sqrt(vectors.shape[1])))
    if representation!='gaussian-td-configurations-v1':raise ValueError('Compatible Gaussian TD fingerprints required')
    parsed=vectors.reshape(len(ids),m,m);density=np.zeros((len(ids),n,n))
    for k,matrix in enumerate(parsed):
        occupied,virtual=np.nonzero(matrix)
        if np.any(occupied<1) or np.any(virtual<1) or np.any(occupied>n) or np.any(virtual>n):
            raise ValueError('Printed orbital index outside the checkpoint space')
        density[k,occupied-1,virtual-1]=matrix[occupied,virtual]
    return ids,energies,density


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('specification',type=Path);p.add_argument('delta_result',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--expected-host',required=True);a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    spec=json.loads(a.specification.read_text());delta=json.loads(a.delta_result.read_text())
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,
        fingerprint_scope='AO-metric overlap of thresholded printed TD amplitudes, including orbital phases and mixing',
        representation_diagnostic='Same fixed Fourier wavevectors and training points; direct target fit examined after the delta-field failure. No control point enters either fit.',cases={})
    a.output.mkdir(parents=True,exist_ok=True)
    for state,case in spec['cases'].items():
        if state!='S1':continue
        old=json.loads(Path(case['baseline_observations_file']).read_text())
        for key in case['baseline_observations_keys']:old=old[key]
        new=delta['cases'][state];rows=[];observations=[];baseline_observations=[]
        for point in case['points']:
            baseline=next(o for o in old if Path(o['path']).stem==point['baseline_stem'])
            baseline_observations.append(dict(baseline,purpose=point['role']))
            baseline_path=Path(baseline['path']);target=Path(point['fchk']);dl,cl=orbitals(baseline_path);dr,cr=orbitals(target)
            for key in ('Atomic numbers','Shell types','Number of primitives per shell','Shell to atom map','Primitive exponents','Contraction coefficients','P(S=P) Contraction coefficients','Current cartesian coordinates'):
                if not np.allclose(dl[key],dr[key],atol=1e-9,rtol=0):raise ValueError('Identical geometry and AO basis required: '+key)
            overlap=overlap_from_complete_orbitals(cl)
            if overlap is None:raise ValueError('Complete MO set does not define an AO metric')
            metric_residual=float(np.max(abs(cr.T@overlap@cr-np.eye(cr.shape[1]))))
            if metric_residual>2e-6:raise ValueError('Target orbitals disagree with common AO metric')
            il,el,tl=fingerprints(baseline_path.with_suffix('.log'),cl.shape[1])
            ir,er,tr=fingerprints(target.with_suffix('.log'),cr.shape[1])
            cross=cl.T@overlap@cr;matches=configuration_transition_overlaps(tl,tr,cross)
            parsed=parse_gaussian_electronic_log(target.with_suffix('.log'))
            strengths={int(t.to_state[1:]):t.oscillator_strength for t in parsed.transitions.transitions}
            source=next(o for o in new['frozen']['fit_observations']+new['controls'] if o['target_sha256']==hashlib.sha256(target.read_bytes()).hexdigest())
            observations.append(dict(phases=source['phases'],energy=baseline['energy']+source['energy'],
                gradient=(np.asarray(baseline['gradient'])+source['gradient']).tolist(),purpose=point['role']))
            rows.append(dict(target=str(target),baseline=str(baseline_path),purpose=point['role'],phases=source['phases'],
                baseline_sha256=baseline['sha256'],target_sha256=source['target_sha256'],
                common_AO_metric_residual=metric_residual,AO_transition_overlaps=abs(matches).tolist(),
                baseline_state_ids=il.tolist(),target_state_ids=ir.tolist(),
                baseline_excitation_eV=(el*27.211386245988).tolist(),target_excitation_eV=(er*27.211386245988).tolist(),
                target_S1_S2_gap_eV=float((er[1]-er[0])*27.211386245988),
                target_S1_oscillator_strength=strengths[1],matched_target_for_baseline_S1=int(ir[np.argmax(abs(matches[0]))])))
        train=[o for o in observations if o['purpose']=='fit'];anchor=next(o for o in train if all(x==0 for x in o['phases']))
        surface,audit=fit_fourier_energy_gradient([o['phases'] for o in train],
            [o['energy']-anchor['energy'] for o in train],[o['gradient'] for o in train],spec['wavevectors'],
            derivative_weight_radian=spec['derivative_weight_radian'])
        checks={}
        for purpose in ('fit','validation'):
            errors=[]
            for o in observations:
                if o['purpose']!=purpose:continue
                e,g,_=surface.derivatives(o['phases']);errors.append(dict(phases=o['phases'],
                    target_relative_energy_cm=(o['energy']-anchor['energy'])*219474.6313705,
                    energy_error_cm=(e-o['energy']+anchor['energy'])*219474.6313705,
                    gradient_errors_cm_per_rad=((g-o['gradient'])*219474.6313705).tolist()))
            checks[purpose]=errors
        report['cases'][state]=dict(points=rows,direct_target_surface=surface.to_dict(),direct_fit_audit=audit,
            direct_fit_errors=checks,thresholded_printed_amplitudes=True)
        baseline_train=[o for o in baseline_observations if o['purpose']=='fit']
        baseline_anchor=next(o for o in baseline_train if all(x==0 for x in o['phases']))
        baseline_fit,baseline_audit=fit_fourier_energy_gradient([o['phases'] for o in baseline_train],
            [o['energy']-baseline_anchor['energy'] for o in baseline_train],[o['gradient'] for o in baseline_train],
            spec['wavevectors'],derivative_weight_radian=spec['derivative_weight_radian'])
        baseline_controls=[]
        for o in baseline_observations:
            if o['purpose']!='validation':continue
            e,g,_=baseline_fit.derivatives(o['phases'])
            baseline_controls.append(dict(phases=o['phases'],energy_error_cm=(e-o['energy']+baseline_anchor['energy'])*219474.6313705,
                gradient_errors_cm_per_rad=((g-o['gradient'])*219474.6313705).tolist()))
        def coefficients(field):
            return np.r_[field.constant_hartree,field.cosine_coefficients_hartree,field.sine_coefficients_hartree]
        delta_fit=MultiMinimumFourierSurface.from_dict(new['frozen']['surface'])
        linearity=float(np.max(abs(coefficients(delta_fit)-(coefficients(surface)-coefficients(baseline_fit)))))
        report['cases'][state]['same_basis_baseline_diagnostic']=dict(surface=baseline_fit.to_dict(),audit=baseline_audit,
            validation=baseline_controls,maximum_least_squares_linearity_residual_hartree=linearity,
            identity='Fit(CAM-PBE0) = Fit(CAM) - Fit(PBE0), with the same training geometry, weights and basis')
        anchored,anchor_audit=fit_fourier_energy_gradient([o['phases'] for o in train],
            [o['energy']-anchor['energy'] for o in train],[o['gradient'] for o in train],spec['wavevectors'],
            derivative_weight_radian=spec['derivative_weight_radian'],anchor_index=train.index(anchor))
        anchored_errors={}
        for purpose in ('fit','validation'):
            residuals=[]
            for o in observations:
                if o['purpose']!=purpose:continue
                e,g,_=anchored.derivatives(o['phases'])
                residuals.append(dict(phases=o['phases'],energy_error_cm=(e-o['energy']+anchor['energy'])*219474.6313705,
                    gradient_errors_cm_per_rad=((g-o['gradient'])*219474.6313705).tolist()))
            anchored_errors[purpose]=residuals
        report['cases'][state]['anchored_direct_fit']=dict(surface=anchored.to_dict(),audit=anchor_audit,errors=anchored_errors)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
