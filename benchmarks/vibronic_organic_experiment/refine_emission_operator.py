"""Complete rotor/bath FC+HT emission at one common temperature."""
from pathlib import Path
import argparse,json,socket,time
import numpy as np
from matrix_trinity.vibronic_product_trace import project_sine_linear_operators,active_dipole_traces,product_dipole_correlation,broadened_trace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('--basis-counts',type=int,nargs='+',default=[61,71]);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(exist_ok=True);prep=a.root/'torsion-refinements-44';field=np.load(prep/'native-fields.npz');bank=np.load(prep/'bath-bank.npz');bath=bank['correlations'];times=bank['times'];mu=field['mu'];gradient=field['torsion_dipole_gradient'];origin=float(bank['origin']);report=dict(host=socket.getfqdn(),temperature_K=298.15,new_electronic_jobs=0,operator='complete linear rotor and bath FC/HT, including signed interference',cases=[])
    for count in a.basis_counts:
        started=time.monotonic();z1=np.load(a.root/f'torsion-thermal-sensitivity-44-basis{count}.npz');z0=np.load(a.root/f'torsion-emission-44/S0-basis{count}.npz');e1=z1['energies_cm'];e0=z0['energies_cm'];v0=z0['sine_coefficients'];pop=np.exp(-(e1-e1[0])/(.6950348004861274*298.15));pop/=pop.sum();keep=int(np.searchsorted(np.cumsum(pop),1-1e-9)+1);v1=z1['sine_coefficients'][:,:keep]
        overlap,dipole=project_sine_linear_operators(v1,v0,[count]*2,z1['bounds'],mu,gradient)
        active,diag=active_dipole_traces(e1[:keep],e0,overlap,dipole,pop[:keep],times)
        components=product_dipole_correlation(active,bath);full=sum(components.values());frozen_active=np.vstack([active[0],np.dot(mu,mu)*active[0],mu[:,None]*active[0]]);frozen=sum(product_dipole_correlation(frozen_active,bath).values())
        old=np.load(a.root/'torsion-path-emission-44/bath-correlation.npz')['correlation'][:len(times)];zero_error=float(abs(frozen-active[0]*old).max()/max(abs(frozen)))
        paths={}
        for label,corr in [('rotorFC',frozen),('fullHT',full)]:
            x,y=broadened_trace(corr,times,origin,fft_padding_factor=4);live=(x>14000)&(x<52000);name=f'emission-{label}-basis{count}.tsv';np.savetxt(a.output/name,np.c_[x[live],y[live]],header='photon_cm dipole_strength_density');paths[label]=name
        np.savez(a.output/f'active-traces-basis{count}.npz',times=times,active=active,full_correlation=full,frozen_correlation=frozen,origin=origin)
        row=dict(basis_per_rotor=count,retained_initial_states=keep,discarded_population=float(pop[keep:].sum()),zero_rotor_derivative_relative_correlation_error=zero_error,zero_time_full_strength=float(full[0].real),zero_time_frozen_strength=float(frozen[0].real),**diag,profiles=paths,elapsed_seconds=time.monotonic()-started);report['cases'].append(row);(a.output/'operator-qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(row,flush=True)
    harmonic=np.load(prep/'harmonic-correlation.npz');x,y=broadened_trace(harmonic['correlation'],harmonic['times'],float(harmonic['origin']),fft_padding_factor=4);live=(x>14000)&(x<52000);np.savetxt(a.output/'harmonic-298.tsv',np.c_[x[live],y[live]],header='photon_cm dipole_strength_density')

if __name__=='__main__':main()
