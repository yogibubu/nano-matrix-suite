"""Independent full-domain trace with a normalized harmonic importance law."""
from pathlib import Path
import pickle,json,sys,subprocess
import numpy as np
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p)for p in(ROOT/'packages').glob('*/src')]
from matrix_sentinel.occupation_regularization import radial_tangent_energies
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0];T=d['T'];beta=1.438776877/T
    r=json.loads((ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_statistics.json').read_text())
    models=dict(TS=d['model'],reactant=HDCPolynomialEnergy(r['zero_point_cm'],r['fundamentals_cm'],r['x_matrix_cm']))
    report={};dest=ROOT/'docs/reports/ethane_full_occupation_20261102'
    for label,m in models.items():
        estimates=[];regularized=[]
        for replica in range(16):
            u=qmc.Sobol(len(m.fundamentals_cm),scramble=True,seed=174902+replica).random_base2(16)
            sums=[];active=[]
            for b in beta:
                n=np.floor(-np.log(np.maximum(u,1e-300))/(b*m.fundamentals_cm)).astype(np.int64)
                linear=n@m.fundamentals_cm
                energy=radial_tangent_energies(n,m.fundamentals_cm,m.x_matrix_cm)
                normal=np.exp(-np.log(-np.expm1(-b*m.fundamentals_cm)).sum())
                w=normal*np.exp(-b*(energy-linear))
                sums.append(w.mean());active.append((w*(abs(energy-(m.energies(n)-m.zero_point_cm))>1e-7)).mean())
            estimates.append(sums);regularized.append(active)
        estimates=np.asarray(estimates);part=estimates.mean(axis=0)
        report[label]=dict(temperatures_K=T.tolist(),partition=part.tolist(),
            standard_error=(estimates.std(axis=0,ddof=1)/4).tolist(),
            regularized_partition_fraction=(np.mean(regularized,axis=0)/part).tolist(),
            replicas=16,samples_per_replica=65536,new_PES_points=0,
            proposal='normalized independent geometric occupations at acquired fundamentals; no cone or molecular reference fit')
        np.savez_compressed(dest/(label+'_harmonic_importance_replicas.npz'),partition=estimates,regularized=regularized)
        print(label,report[label],flush=True)
    (dest/'harmonic_importance.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
