"""User-requested fixed MC scale 0.67; independent CAS(2,M) bound diagnostics.

New scales are literal 0.67 and exact 2/3, never fitted to indole or targets.
The legacy indole-anchored scale is retained only as a numerical comparison.
The CAS(2,3) bound motivates a possible reference, not a universal derivation.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import fci
from natural_static_measure import indices
from automatic_crossover import determine
from fit_static_occupation_law import read,sha,stats,EV


def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    args.output.mkdir(parents=True,exist_ok=True)
    # Define prospective constants before reading any molecular occupations or targets.
    fixed_scales=[('scale067',.67),('CAS23_reference',2/3)]
    fixtures=[]
    for m in [1,2,3,4,8]:
        ci=np.eye(m)/np.sqrt(m)
        dm=fci.direct_spin1.make_rdm1s(ci,m,(1,1))
        for matrix in dm:np.testing.assert_allclose(matrix,np.eye(m)/m,rtol=0,atol=1e-14)
        value=indices(dm)['I_ND'];bound=1-1/m
        np.testing.assert_allclose(value,bound,rtol=0,atol=1e-14)
        fixtures.append(dict(CAS=[2,m],I_ND=value,analytic_bound=bound,pure_pair_superposition=True))
    # Minimal ground plus two distinct spin-adapted single-excitation channels.
    channel_ci=[]
    for virtual in [None,1,2]:
        ci=np.zeros((3,3))
        if virtual is None:ci[0,0]=1.
        else:ci[0,virtual]=ci[virtual,0]=1/np.sqrt(2)
        np.testing.assert_allclose(fci.spin_op.spin_square(ci,3,(1,1))[0],0,rtol=0,atol=1e-14)
        channel_ci.append(ci)
    channel_dm=[fci.direct_spin1.make_rdm1s(ci,3,(1,1)) for ci in channel_ci]
    channel_indices=[indices(dm)['I_ND'] for dm in channel_dm]
    np.testing.assert_allclose(channel_indices,[0,.5,.5],rtol=0,atol=1e-14)
    mean_state_index=float(np.mean(channel_indices))
    mixed_density_index=indices(np.mean(np.asarray(channel_dm),axis=0))['I_ND']
    np.testing.assert_allclose([mean_state_index,mixed_density_index],[1/3,.5],rtol=0,atol=1e-14)
    occupations=read(args.data/'occupations.json');ensembles={}
    for key,s in occupations['states'].items():
        group,name=key.rsplit('/',1)
        ensembles.setdefault(group,[]).append(dict(name=name,weight=1.,spin_natural_occupations=s['descriptor']['spin_natural_occupations']))
    legacy_card=read(args.data/'crossover_calibration_card.json')
    scales=fixed_scales+[('legacy_indole_anchor',legacy_card['Dstar'])]
    # Coefficients use occupations alone, before reference targets are opened.
    models=[]
    for label,scale in scales:
        card=dict(schema='experimental.common-state-antiparallel-crossover.v1',law='saturating_power_20_30',descriptor='I_ND',Dstar=scale,power=6,
                  status='Fixed 0.67 scale requested by user; CAS(2,3) is a possible model reference, not a universal derivation' if label=='scale067' else label)
        applied={g:determine(states,card) for g,states in ensembles.items()}
        for g,states in ensembles.items():
            np.testing.assert_allclose(determine(states[::-1],card)['CAS_antiparallel'],applied[g]['CAS_antiparallel'],rtol=0,atol=1e-14)
        models.append(dict(label=label,scale=scale,card=card,applications=applied))
    rows=read(args.data/'statewise_diagnostic_rejected.json')['rows']
    for model in models:
        predictions=[]
        for row in rows:
            group=row['lower'].rsplit('/',1)[0];b=model['applications'][group]['CAS_antiparallel']
            predicted=row['baseline_bos0_ev']+b*sum(row['response_ev'])
            predictions.append(dict(id=row['id'],common_b=b,predicted_ev=predicted,error_ev=predicted-row['target_ev']))
        model['benchmark_statistics']=stats(np.array([r['error_ev'] for r in predictions]),np.array([r['weight'] for r in rows]))
        model['predictions']=predictions
        b=model['applications']['indole']['CAS_antiparallel'];energies={}
        for name in ['S0','Lb','La']:
            r=occupations['states']['indole/'+name]['energy_record']
            energies[name]=r['average20_energy']+(b-.2)*(r['Kos']-r['Cos'])
        model['indole']=dict(common_b=b,Lb_ev=(energies['Lb']-energies['S0'])*EV,La_ev=(energies['La']-energies['S0'])*EV,gap_ev=(energies['La']-energies['Lb'])*EV)
    # Replay the existing verified procedure before comparing the new constants.
    previous=read(args.data/'occupation_power6.json')
    np.testing.assert_allclose(models[-1]['benchmark_statistics']['MAE_ev'],previous['training_statistics']['MAE_ev'],rtol=0,atol=1e-13)
    # Explicit nonadditivity of any nonlinear global mixing of an additive index.
    card=models[0]['card'];d=.25
    b=lambda x:.2+.1*min(1.,(x/card['Dstar'])**6)
    defect=2*(b(2*d)-b(d))
    assert defect>1e-3
    (args.output/'calibration_card.json').write_text(json.dumps(models[0]['card'],indent=2)+'\n')
    output=dict(request=dict(driver_sha256=sha(Path(__file__)),application_helper_sha256=sha(Path(__file__).with_name('automatic_crossover.py')),
                             measure_helper_sha256=sha(Path(__file__).with_name('natural_static_measure.py')),
                             source_sha256={p.name:sha(p) for p in [args.data/'occupations.json',args.data/'statewise_diagnostic_rejected.json',args.data/'occupation_power6.json',args.data/'crossover_calibration_card.json']},
                             exponent=6,parameter_fitting=False,new_scales_selected_without_target_energies=True,
                             scope='Fixed-scale diagnostic; old molecular observations remain development data, not a blind validation'),
                host=platform.node(),status='PASS',CAS_pair_reference_checks=fixtures,models=models,
                minimal_two_channel_reference=dict(CAS=[2,3],states=['closed-shell ground','single h->v1 singlet','single h->v2 singlet'],
                                                  state_I_ND=channel_indices,mean_state_I_ND=mean_state_index,mixed_density_I_ND=mixed_density_index,
                                                  singlet_CSF_dimension_CAS22=3,singlet_CSF_dimension_CAS23=6,
                                                  scale_is_maximum_not_ensemble_mean=True),
                size_consistency_counterexample=dict(fragment_D=d,fragment_b=b(d),combined_b=b(2*d),energy_defect_per_unit_fragment_response=defect),
                theoretical_status='Exact CAS(2,M) bound verified. Selecting M=3 as a universal normalization is an additional model convention; rounding 2/3 to 0.67 does not establish a unique nonempirical functional.')
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n')
    for model in models:print(model['label'],model['scale'],model['benchmark_statistics'],model['indole'],flush=True)


if __name__=='__main__':main()
