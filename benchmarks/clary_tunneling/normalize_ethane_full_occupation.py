"""Rao--Blackwellized frozen WL normalization from a certified low band."""
from pathlib import Path
import json,pickle,sys,subprocess,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p)for p in(ROOT/'packages').glob('*/src')]
from matrix_sentinel.occupation_regularization import exact_low_energy_states


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Mac Studio required')
    parser=argparse.ArgumentParser();parser.add_argument('--sector',choices=['TS','reactant'],default='TS');args=parser.parse_args()
    out=ROOT/'docs/reports/ethane_full_occupation_20261102'/('reactant_eta_0p25' if args.sector=='reactant' else 'eta_0p25')
    r=json.loads((out/'diagnostics.json').read_text());c=pickle.loads((out/'rewl_checkpoint.pickle').read_bytes())
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0];m=d['model']
    if args.sector=='reactant':
        from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
        source=json.loads((ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_statistics.json').read_text())
        m=HDCPolynomialEnergy(source['zero_point_cm'],source['fundamentals_cm'],source['x_matrix_cm'])
    bins=320;edge=45000.;low_bins=21;ceiling=edge*low_bins/bins
    states,energy=exact_low_energy_states(m.fundamentals_cm,m.x_matrix_cm,ceiling)
    rho=np.array(r['density_of_states_by_ladder']);scale=len(states)/rho[:,:low_bins].sum(axis=1)
    hist=c['production_hist'];mom=c['moments'];windows=len(hist)//4;beta=1.438776877/d['T'];part=[]
    for g in range(4):
        ids=slice(g*windows,(g+1)*windows);count=hist[ids].sum(axis=0);sums=mom[ids].sum(axis=0)
        avg=np.divide(sums,count[:,None,None],out=np.zeros_like(sums),where=count[:,None,None]>0)
        high=(rho[g,low_bins:,None]*avg[low_bins:,:,0]).sum(axis=0)*scale[g]
        part.append(high+np.exp(-beta[:,None]*energy[None,:]).sum(axis=1))
    np.savez_compressed(out/'exact_normalization_anchor.npz',states=states,energies_cm=energy,scale_by_ladder=scale,
        corrected_partition_by_ladder=part,low_bins=low_bins,energy_ceiling_cm=ceiling)
    part=np.array(part);report=dict(temperatures_K=d['T'].tolist(),energy_ceiling_cm=ceiling,
        exact_state_count=len(states),scale_by_ladder=scale.tolist(),partition=part.mean(axis=0).tolist(),
        standard_error=(part.std(axis=0,ddof=1)/2).tolist(),
        independent_of_rate_or_PES_reference=True,new_PES_points=0,
        definition='exact trace below a certified energy ceiling; same frozen WHAM DOS above it, normalized by its exact count')
    (out/'exact_normalization.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
