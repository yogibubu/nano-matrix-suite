"""Independent randomized lattice-sum check of the full coupled WL model.

The positive linear minorant defines a normalized geometric importance law.
This is a check of the existing WL calculation, not its DOS replacement.
No potential energies or electronic calculations are acquired.
"""
from pathlib import Path
import argparse,json,pickle,subprocess,sys
import numpy as np
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p)for p in (ROOT/'packages').glob('*/src')]
from matrix_sentinel.occupation_regularization import radial_tangent_energies
from matrix_trinity.statistical_partition import matched_occupation_partition,matched_occupation_energies


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Mac Studio required')
    p=argparse.ArgumentParser();p.add_argument('--power',type=int,default=16);p.add_argument('--replicas',type=int,default=16);a=p.parse_args()
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0]
    m=d['model'];T=d['T'];b=1.438776877/T;minorant=.5*(m.fundamentals_cm-np.diag(m.x_matrix_cm))
    matched=matched_occupation_partition(m,inverse_temperatures=b,max_total_quanta=d['maximum'])
    exactold=np.exp(matched['log_partition']+b*m.zero_point_cm)
    estimates=[];previous=[];high=[];changed=[];outside=[]
    for k in range(a.replicas):
        u=qmc.Sobol(len(minorant),scramble=True,seed=981303+k).random_base2(a.power)
        current=[];old=[];h=[];r=[];end=[]
        for t,beta in enumerate(b):
            n=np.floor(-np.log(np.maximum(u,1e-300))/(beta*minorant)).astype(np.int64)
            linear=n@minorant;normal=np.exp(-np.log(-np.expm1(-beta*minorant)).sum())
            e=radial_tangent_energies(n,m.fundamentals_cm,m.x_matrix_cm)
            w=normal*np.exp(-beta*(e-linear));raw=m.energies(n)-m.zero_point_cm
            unique,inverse=np.unique(n,axis=0,return_inverse=True)
            eo=matched_occupation_energies(m,unique,matched)[inverse]-m.zero_point_cm
            current.append(w.mean());old.append((normal*np.exp(-beta*(eo-linear))).mean())
            h.append((w*(n.sum(axis=1)>2)).mean());r.append((w*(abs(raw-e)>1e-7)).mean())
            end.append((w*(e>=45000)).mean())
        estimates.append(current);previous.append(old);high.append(h);changed.append(r);outside.append(end)
        print('REPLICA',k,current[-1],flush=True)
    def se(x):return np.std(x,axis=0,ddof=1)/np.sqrt(len(x))
    # The previous cone model has an exact finite-plus-geometric partition.
    # Its same-sample difference is an unbiased control variate; no molecular
    # reference rate or potential data enter this variance reduction.
    differences=np.asarray(estimates)-np.asarray(previous)
    means=exactold+differences.mean(axis=0)
    out=dict(temperatures_K=T.tolist(),partition=means.tolist(),standard_error=se(differences).tolist(),
        raw_partition=np.mean(estimates,axis=0).tolist(),raw_standard_error=se(estimates).tolist(),
        control_variate='exact partition of the previous cone occupation model; coefficient one fixed a priori',
        replicas=a.replicas,samples_per_replica=2**a.power,all_modes=len(minorant),mixed_pairs=171,
        old_exact_partition=exactold.tolist(),old_importance_partition=np.mean(previous,axis=0).tolist(),
        old_importance_standard_error=se(previous).tolist(),
        old_importance_relative_error=(np.mean(previous,axis=0)/exactold-1).tolist(),
        full_vs_old_partition_change=(means/exactold-1).tolist(),
        beyond_two_quanta_fraction=(np.mean(high,axis=0)/means).tolist(),
        regularized_fraction=(np.mean(changed,axis=0)/means).tolist(),
        outside_WL_energy_window_fraction=(np.mean(outside,axis=0)/means).tolist(),new_PES_points=0,
        purpose='independent normalized geometric importance check of WL; all 171 mixed occupation couplings retained')
    dest=ROOT/'docs/reports/ethane_full_occupation_20261102';dest.mkdir(parents=True,exist_ok=True)
    (dest/'independent_partition.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
    np.savez_compressed(dest/'independent_partition_replicas.npz',full=estimates,previous=previous,
        high=high,changed=changed,outside=outside,temperatures_K=T)


if __name__=='__main__':main()
