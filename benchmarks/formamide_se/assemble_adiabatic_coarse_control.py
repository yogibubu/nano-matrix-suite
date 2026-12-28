"""Provisional single-grid tensors for early SE diagnostics, never convergence."""
import hashlib,json,os
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical assembly only')
    out=BASE/'adiabatic_3D/coarse_tensors';out.mkdir(parents=True,exist_ok=True)
    counters=json.loads((BASE/'adiabatic_3D/matched_counterterms/results.json').read_text());reports={}
    for label in ('parent','13C','15N','D_syn','D_anti'):
        folder=BASE/'adiabatic_3D/isotopes'/label/'Sbig_k2'
        if json.loads((folder/'status.json').read_text())['stage']!='diagnostic_complete':raise ValueError('Incomplete coarse isotope')
        row=json.loads((folder/'results.json').read_text())[-1]
        source=np.load(ROOT/f'mixed_rotation_inputs/2D_{label}.npz')
        if hashlib.sha256((ROOT/'isotope_fields/transformed'/f'{label}.npz').read_bytes()).hexdigest()!=counters[label]['source_field_sha256']:
            raise ValueError('Changed full isotope field')
        Be=np.array(row['equilibrium_tensor_MHz']);_,axes=np.linalg.eigh(Be);axes=axes[:,::-1]
        for axis in range(3):
            if axes[:,axis]@source['principal_to_chart_rotation'].T[:,axis]<0:axes[:,axis]*=-1
        R=axes.T
        if np.max(abs(R-source['principal_to_chart_rotation']))>1e-6 or np.linalg.det(R)<0:raise ValueError('Frame mismatch')
        full=np.array(counters[label]['full_molecular_VPT2_MHz']);reduced=np.array(counters[label]['model_VPT2_MHz'])
        hybrid=np.array(row['rotational_tensor_MHz'])+R.T@np.diag(full-reduced)@R
        delta=np.linalg.eigvalsh(hybrid)[::-1]-np.linalg.eigvalsh(Be)[::-1]
        np.savez_compressed(out/f'3D_{label}.npz',reference_A=source['reference_A'],masses_amu=source['masses_amu'],
            equilibrium_tensor_MHz=Be,correction_tensor_MHz=hybrid-Be,DeltaVib_MHz=delta,numerically_qualified=False)
        reports[label]=dict(DeltaVib_MHz=delta.tolist(),paired_replacement_tensor_MHz=row['paired_replacement_tensor_MHz'])
    save(out/'provisional_summary.json',dict(rows=reports,final_SE_ready=False,
        scope='Single coarse grid; initialization and diagnostic only. Final mesh/domain/state controls pending.',new_QM_jobs=0))
    print(json.dumps(reports),flush=True)


if __name__=='__main__':main()
