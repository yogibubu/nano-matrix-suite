"""Separate basis, domain, quadrature and finite spectral truncation controls."""
from pathlib import Path
import argparse,json,sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import save,verified_host
import numpy as np
from scipy.special import logsumexp
from matrix_dvr.convergence import assess_convergence
from matrix_dvr.analytic_fit_policy import POLICY_ID,POLICY_SHA256


def run(output):
    verified_host();root=output/'coupled_bend';T=np.array([150.,170.,200.,250.,300.,400.,600.]);beta=1.4387768775039338/T
    audits=json.loads((root/'coordinate_audit.json').read_text());reports=[]
    for arc,L,n,nb,previous_L,previous_n,quadrature in [(0.,1.4,33,29,1.2,29,82),(-1.,3.8,41,37,3.4,41,98)]:
        folder=root/f's{arc:+.2f}'
        paths=dict(final=folder/f'spectrum_L{L:.3f}_N{n}.npz',basis=folder/f'spectrum_L{L:.3f}_N{nb}.npz',
            domain=folder/f'spectrum_L{previous_L:.3f}_N{previous_n}.npz',
            quadrature=folder/f'spectrum_L{L:.3f}_N{n}_Q{quadrature}.npz')
        levels={k:np.load(p)['energies_cm'] for k,p in paths.items()}
        def logq(e):return logsumexp(-beta[:,None]*e,axis=1)
        controls={}
        for key in ('basis','domain','quadrature'):
            count=min(len(levels['final']),len(levels[key]))
            delta=abs((logq(levels['final'][:count])-logq(levels[key][:count]))/beta)
            controls[key]=dict(levels_compared=count,maximum_free_energy_change_cm=float(max(delta)),free_energy_change_cm=delta,
                first_six_level_control=assess_convergence([levels[key][:6],levels['final'][:6]],tolerance_cm=10.))
        q=logq(levels['final']);E=levels['final'];missing=(n*n-len(E))*np.exp(-beta*E[-1]-q)
        missing_F=np.log1p(missing)/beta
        residual=np.load(paths['final'])['residuals_cm']
        coordinate=next(r for r in audits['profiles'] if r['arc_A_sqrt_amu']==arc)
        qualified=bool(coordinate['all_coordinate_and_metric_checks_passed']
            and all(r['maximum_free_energy_change_cm']<=10 and r['first_six_level_control']['converged'] for r in controls.values())
            and max(missing_F)<=10 and max(residual)<=1e-4)
        reports.append(dict(arc_A_sqrt_amu=arc,conditional_spectrum_qualified=qualified,temperatures_K=T,
            ground_energy_cm=float(E[0]),first_six_energies_cm=E[:6],first_six_excitation_energies_cm=E[:6]-E[0],
            levels_retained=len(E),basis_dimension=n*n,log_partition=q,convergence_controls=controls,
            finite_basis_omitted_partition_relative_upper_bound=missing,
            finite_basis_omitted_partition_free_energy_upper_bound_cm=missing_F,
            maximum_eigensolver_residual_cm=float(max(residual)),
            finite_basis_bound_is_not_an_infinite_Hilbert_space_bound=True,
            source_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}))
    save(root/'qualification.json',dict(protocol_id=POLICY_ID,protocol_sha256=POLICY_SHA256,
        coordinate_protocol_id='dvr-eckart-coordinate-jet.v1',profiles=reports,
        conditional_coupled_bending_qualified=all(r['conditional_spectrum_qualified'] for r in reports),
        no_new_source_PES_evaluations=True,no_source_Hessian_or_electronic_job=True,
        number_of_other_transverse_coordinates_held_fixed=3,angular_phase_never_required_at_linearity=True,
        numerical_controls_do_not_validate_unsampled_PES_regions=True,
        complete_molecular_rates_qualified=False))
    for r in reports:print(r['arc_A_sqrt_amu'],r['conditional_spectrum_qualified'],r['ground_energy_cm'],
        {k:v['maximum_free_energy_change_cm'] for k,v in r['convergence_controls'].items()},max(r['finite_basis_omitted_partition_free_energy_upper_bound_cm']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
