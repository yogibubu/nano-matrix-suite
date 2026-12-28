"""Independent IRC/finite-difference checks of the internal transverse fix."""
from pathlib import Path
import json
import numpy as np
from start_molecular_rates import Surface, modes, MASS_H
from h_ch4_internal_path import adaptive_irc, valence_transverse_modes
from qualify_public_pes import hessian, gradient, BOHR_ANG, EH_KCAL

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'docs/reports/clary_applications_20261024'


def run():
    original=json.loads((REPORT/'h_ch4_molecular_rates_initial.json').read_text())
    corrected=json.loads((REPORT/'h_ch4_molecular_rates_internal.json').read_text())
    if len(corrected['IRC'])!=34 or corrected['IRC_status']=='running':
        raise RuntimeError('complete corrected molecular path required')
    xyz=np.array(json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']['xyz_A'])
    masses=np.array([MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H])
    roots=np.repeat(np.sqrt(masses),3)
    pes=Surface('ch52008');_,vec=modes(pes,xyz,masses)
    comparisons=[]
    # Independently tighten ODE tolerances, halve max step and sample the same arcs.
    for sign in [-1,1]:
        sol,descent=adaptive_irc(pes,xyz,masses,vec[:,0],sign,max_step=.005,rtol=5e-10,atol=5e-11)
        for entry in [r for r in corrected['IRC'] if r['branch']==sign]:
            arc=abs(entry['arc_A_sqrt_amu']);point=(sol.sol(arc)/roots).reshape(6,3)
            coarse=valence_transverse_modes(pes,point,masses,step=2e-4)
            fine=valence_transverse_modes(pes,point,masses,step=1e-4)
            cart,_=modes(pes,point,masses,descent(arc,sol.sol(arc)))
            row=dict(branch=sign,arc_A_sqrt_amu=arc,
                geometry_refinement_max_A=float(np.max(abs(point-np.array(entry['xyz_A'])))),
                IRC_refinement_max_frequency_change_cm=float(np.max(abs(fine['frequencies_cm']-entry['transverse_frequencies_cm']))),
                derivative_step_max_frequency_change_cm=float(np.max(abs(coarse['frequencies_cm']-fine['frequencies_cm']))),
                internal_min_cm=float(min(fine['frequencies_cm'])),
                cartesian_min_cm=float(min(cart)),metric_condition=fine['metric_condition'])
            # At three geometries per branch verify the full chain rule using
            # independently differentiated Cartesian energies and reconstruction.
            if entry['step'] in [0,40,160]:
                chart=fine['chart'];q=chart.q;dq=np.eye(12)*2e-4
                j=chart.jacobian(2e-4)
                gx=gradient(lambda v:pes(v.reshape(6,3)),point.ravel(),h=1e-4)
                hx=hessian(pes,point,1e-4)
                contraction=np.zeros((12,12));x0=chart.reconstruct(q).ravel()
                for i in range(12):
                    for k in range(i+1):
                        if i==k:
                            second=(chart.reconstruct(q+dq[i]).ravel()-2*x0+chart.reconstruct(q-dq[i]).ravel())/(2e-4)**2
                        else:
                            second=(chart.reconstruct(q+dq[i]+dq[k]).ravel()-chart.reconstruct(q+dq[i]-dq[k]).ravel()
                                    -chart.reconstruct(q-dq[i]+dq[k]).ravel()+chart.reconstruct(q-dq[i]-dq[k]).ravel())/(4*(2e-4)**2)
                        contraction[i,k]=contraction[k,i]=gx@second
                chain=j.T@hx@j+contraction
                row['chain_rule_max_abs_hessian_error']=float(np.max(abs(chain-fine['partial_hessian'])))
                row['coordinate_curvature_hessian_norm']=float(np.linalg.norm(contraction))
            comparisons.append(row)
            print(json.dumps(row),flush=True)
    saddle=valence_transverse_modes(pes,xyz,masses)
    ev,u=np.linalg.eigh(saddle['metric']);invroot=(u/np.sqrt(ev))@u.T
    eig=np.linalg.eigvalsh(invroot@saddle['partial_hessian']@invroot)
    internal_saddle=np.sign(eig)*np.sqrt(abs(eig)*BOHR_ANG**2/EH_KCAL)*5140.4871437158
    cartesian_saddle,_=modes(pes,xyz,masses)
    summary=dict(
        model='bond_adapted_internal_valence_surface',machine='local laptop',
        stationary_cartesian_internal_max_frequency_difference_cm=float(max(abs(internal_saddle-cartesian_saddle))),
        original_negative_points=sum(not r['all_transverse_positive'] for r in original['IRC']),
        adaptive_cartesian_negative_points=sum(r['cartesian_min_cm']<0 for r in comparisons),
        adaptive_internal_negative_points=sum(r['internal_min_cm']<0 for r in comparisons),
        sampled_points=len(comparisons),minimum_internal_frequency_cm=min(r['internal_min_cm'] for r in comparisons),
        max_geometry_refinement_A=max(r['geometry_refinement_max_A'] for r in comparisons),
        max_IRC_refinement_frequency_cm=max(r['IRC_refinement_max_frequency_change_cm'] for r in comparisons),
        max_derivative_step_frequency_cm=max(r['derivative_step_max_frequency_change_cm'] for r in comparisons),
        max_chain_rule_hessian_error=max(r.get('chain_rule_max_abs_hessian_error',0) for r in comparisons),
        energy_uphill_steps=sum(sum(b['electronic_relative_cm']>a['electronic_relative_cm']+1e-6
            for a,b in zip([r for r in corrected['IRC'] if r['branch']==s],
                           [r for r in corrected['IRC'] if r['branch']==s][1:])) for s in [-1,1]),
        frequency_clipping=False,automatic_ESALC_chart=False,molecular_SCT_rates_qualified=False,
        comparison=comparisons)
    if summary['adaptive_internal_negative_points'] or summary['energy_uphill_steps']:
        raise RuntimeError('internal spectrum or IRC monotonicity validation failed')
    if (summary['max_geometry_refinement_A']>1e-5
            or summary['max_IRC_refinement_frequency_cm']>1.
            or summary['max_derivative_step_frequency_cm']>1.
            or summary['stationary_cartesian_internal_max_frequency_difference_cm']>.01):
        raise RuntimeError('IRC or derivative-step convergence failed')
    (REPORT/'h_ch4_internal_path_validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k!='comparison'}),flush=True)


if __name__=='__main__':run()
