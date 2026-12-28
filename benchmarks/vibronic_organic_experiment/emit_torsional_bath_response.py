"""Emit matched FC/HT profiles for the specified adiabatic bath response."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from matrix_trinity.vibronic_product_trace import project_sine_linear_operators,active_dipole_traces,product_dipole_correlation,broadened_trace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--basis-counts',type=int,nargs='+',default=[41,51]);p.add_argument('--mode-counts',type=str,nargs='+',default=['3','6','88']);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    directory=a.root/'torsion-bath-response-44';field=np.load(a.root/'torsion-refinements-44/native-fields.npz');bank=np.load(a.root/'torsion-refinements-44/bath-bank.npz');mu=field['mu'];gradient=field['torsion_dipole_gradient'];times=bank['times'];bath=bank['correlations'];report=dict(host=socket.getfqdn(),new_electronic_jobs=0,model='Leading adiabatic bath response with the same reference FC/HT operator and analytic bath trace',full_coupled_VCI=False,cases=[])
    for modes in a.mode_counts:
        for count in a.basis_counts:
            z1=np.load(directory/f'S1-modes{modes}-basis{count}.npz');z0=np.load(directory/f'S0-modes{modes}-basis{count}.npz');e1=z1['energies_cm'];e0=z0['energies_cm'];pops=np.exp(-(e1-e1[0])/(.6950348004861274*298.15));Z=float(pops.sum());pops/=Z;keep=int(np.searchsorted(np.cumsum(pops),1-1e-9)+1);overlap,dipole=project_sine_linear_operators(z1['sine_coefficients'][:,:keep],z0['sine_coefficients'],[count]*2,z1['bounds'],mu,gradient);active,diag=active_dipole_traces(e1[:keep],e0,overlap,dipole,pops[:keep],times);corr=sum(product_dipole_correlation(active,bath).values());x,y=broadened_trace(corr,times,float(bank['origin']),fft_padding_factor=4);live=(x>14000)&(x<52000);path=directory/f'emission-response{modes}-basis{count}.tsv';np.savetxt(path,np.c_[x[live],y[live]],header='photon_cm dipole_strength_density');row=dict(bath_selection=modes,initial_selected_bath_modes=int(z1['mode_count']),final_selected_bath_modes=int(z0['mode_count']),basis_per_rotor=count,relative_partition=Z,initial_ground_energy_cm=float(e1[0]),final_ground_energy_cm=float(e0[0]),discarded_initial_population=float(pops[keep:].sum()),**diag,profile=path.name);report['cases'].append(row);(directory/'response-emission.json').write_text(json.dumps(report,indent=2)+'\n');print(row,flush=True)

if __name__=='__main__':main()
