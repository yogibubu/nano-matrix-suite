"""Separate Ic structural-centroid and measured effective-exchange information."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','fit','experimental','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_rovib.exchange_effective import lowest_branch_exchange_progression,exchange_component_tensors,fit_effective_exchange_progression
    if (a.output/'result.json').exists():raise FileExistsError('Preserve completed exchange assessment')
    model=json.loads(a.model.read_text());fit=json.loads(a.fit.read_text())
    exp=json.loads(a.experimental.read_text())['Ic'];observed=np.array([[35288.,2084.6937,1949.7643],[35288.,2083.6092,1949.3169]])
    if fit.get('observable')!='rotational_constants':raise ValueError('Explicit MHz centroid refinement required')
    original=np.array([row['dressed_principal_ABC_MHz'] for row in model['sectors']])
    # Order by the sign of the measured B+C difference for a magnitude control;
    # this is not an assignment of experimental spin labels to DVR parity.
    ordered=original[np.argsort(original[:,1:].sum(axis=1))[::-1]]
    measured_difference=observed[0]-observed[1]
    centroid=np.array(fit['predicted_centroid_ABC_MHz']);centroid[0]=35288.
    predicted_difference=ordered[0]-ordered[1];predicted_difference[0]=0.
    raw=lowest_branch_exchange_progression(np.diag(centroid),np.diag(predicted_difference))
    effective=lowest_branch_exchange_progression(np.diag(centroid),np.diag(measured_difference))
    experimental_reduction=lowest_branch_exchange_progression(np.diag(observed.mean(axis=0)),np.diag(measured_difference))
    rows=[]
    for J in range(2,6):
        values=[float(x['delta_frequency_MHz']) for x in exp['doublets'] if x['resolved_in_list'] and x['quantum_numbers'][0]==J]
        rows.append(dict(J_upper=J,observed_min_MHz=min(values),observed_max_MHz=max(values),
            observed_mean_MHz=float(np.mean(values)),ab_initio_quadratic_MHz=raw[J-1]['A_minus_B_MHz'],
            measured_exchange_on_structural_centroid_MHz=effective[J-1]['A_minus_B_MHz'],
            published_component_constants_MHz=experimental_reduction[J-1]['A_minus_B_MHz']))
    calibrated=fit_effective_exchange_progression(np.diag(centroid),[r['J_upper'] for r in rows],
        [r['observed_mean_MHz'] for r in rows],training_mask=[True,True,True,False],
        initial_BC_MHz=measured_difference[1:])
    for row,pred in zip(rows,calibrated['predicted_splitting_MHz']):row['transition_calibrated_exchange_MHz']=pred
    report=dict(scope='Effective exchange calibrated to measured doublets; structural centroid preserved; J=5 reserved',
        independent_splitting_prediction=False,new_QM=0,geometry_changed=False,
        fixed_A_MHz=35288.,fixed_A_status='Same theory-fixed A as experimental reduction; not an experimental observation',
        measured_A_minus_B_tensor_MHz=np.diag(measured_difference).tolist(),
        ab_initio_magnitude_ordered_difference_tensor_MHz=np.diag(predicted_difference).tolist(),
        effective_replacement_tensor_MHz=np.diag(measured_difference-predicted_difference).tolist(),
        centroid_ABC_MHz=centroid.tolist(),component_tensors_MHz=exchange_component_tensors(np.diag(centroid),np.diag(measured_difference)).tolist(),
        rows=rows,transition_calibration=calibrated,experimental_source='Blanco et al., JACS 128 (2006), Table 8 and SI Table 15; DOI 10.1021/ja0618393',
        limitations=['Quadratic isolated-band operator; no hyperfine or distortion contribution',
          'J=2-4 group means are calibration inputs; J=5 reserved within this effective model',
          'Parity-to-experimental-label assignment remains unestablished',
          'Ab initio splitting discrepancy remains unresolved; zero-J gap not inferred'],
        source_sha256={str(v):hashlib.sha256(v.read_bytes()).hexdigest() for v in (a.model,a.fit,a.experimental,Path(__file__))})
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    x=np.arange(2,6);mid=np.array([r['observed_mean_MHz'] for r in rows])
    yerr=np.array([mid-[r['observed_min_MHz'] for r in rows],[r['observed_max_MHz'] for r in rows]-mid])
    for ax in axes:
        ax.errorbar(x,mid,yerr=yerr,fmt='s',color='#20252b',capsize=4,label='Observed hyperfine ranges')
        ax.plot(x,[r['transition_calibrated_exchange_MHz'] for r in rows],'o-',color='#227b75',label='Effective exchange: fit J=2-4; reserve J=5')
        ax.set(xlabel='Upper rotational quantum number J',ylabel='Doublet separation / MHz',xticks=x)
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    axes[0].plot(x,[r['ab_initio_quadratic_MHz'] for r in rows],'o--',color='#b1483f',label='Current ab initio quadratic response')
    axes[0].set_title('(a) Prediction and calibrated representation',loc='left',fontsize=10)
    axes[1].set_title('(b) Experimental scale (calibrated term)',loc='left',fontsize=10)
    axes[0].legend(frameon=False,fontsize=7);axes[1].legend(frameon=False,fontsize=7)
    for ext in ('pdf','png'):fig.savefig(a.output/('Ic_effective_exchange.'+ext),dpi=200)
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
