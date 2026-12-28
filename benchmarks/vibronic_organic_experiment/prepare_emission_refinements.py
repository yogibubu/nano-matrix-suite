"""Prepare same-temperature harmonic and complete active/bath optical traces."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from matrix_smith import build_vibronic_esalc_chart,build_gic_b_matrix
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,align_gaussian_vibronic_data,gaussian_force_field_in_esalc
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,ESALCHarmonicState,PHASE_PER_CM_FS
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
from matrix_trinity.vibronic_observables import harmonic_operator_spectrum
from qualify_torsional_emission import rotor_tangent
from scipy.linalg import null_space


def load_model(path):
    z=np.load(path);return HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','organic','output','executable'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(exist_ok=True);times=np.arange(2049)*.25;report=dict(host=socket.getfqdn(),temperature_K=298.15,time_step_fs=.25,time_points=len(times),new_electronic_jobs=0)
    harmonic=a.output/'harmonic-correlation.npz'
    if not harmonic.exists():
        model=load_model(a.organic/'calculations/p-terphenyl-emission/model.npz');z=harmonic_vibronic_correlation(model,times,temperature_K=298.15,kind='emission',include_origin=False,backend='cpp',native_executable=a.executable);np.savez(harmonic,correlation=z['correlation'],origin=z['origin_cm'],times=times);print('Same-temperature harmonic completed',flush=True)
    fields=a.output/'native-fields.npz'
    if not fields.exists():
        chart=build_vibronic_esalc_chart(a.organic/'inputs/p-terphenyl.xyzin');states=[];data=[];backs=[];plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text())
        for label in ('S0','S1'):
            d=read_gaussian_vibronic_data(next((a.organic/'inputs/inputs').glob('p-terphenyl*'+label+'-f.fchk')))
            d=align_gaussian_vibronic_data(d,data[0] if data else dict(d,coordinates_bohr=np.asarray(chart.reference_coordinates_angstrom)/.529177210903));state,back,_=gaussian_force_field_in_esalc(d,chart);states.append(state);data.append(d);backs.append(back)
        B=np.asarray(build_gic_b_matrix(chart,coordinates_angstrom=data[1]['coordinates_bohr']*.529177210903).rows)*.529177210903;active=np.linalg.qr(B@rotor_tangent(data[1]['coordinates_bohr'],plan))[0];bath=null_space(active.T);values=dict(bath=bath)
        for j,(s,d,back) in enumerate(zip(states,data,backs)):
            G=np.linalg.inv(bath.T@np.linalg.solve(s.metric_inverse_amu,bath));F=bath.T@s.force_constants_hartree@bath;bs=ESALCHarmonicState((F+F.T)/2,(G+G.T)/2,bath.T@s.reference_esalc,s.coordinate_identity+'-two-rotor-bath',bath.T@s.gradient_hartree,s.label);w,T,_,_=bs.modes()
            for k,v in dict(xyz=d['coordinates_bohr'],mass=d['masses_amu'],normal_map=back@bath@T/np.sqrt(w)[None,:],frequencies=w).items():values[f'{k}{j}']=v
        electronic=data[1]['electronic'];values['mu']=electronic['transition_dipole_au'];values['dipole_gradient_cartesian']=electronic['electric_gradient_cartesian'];values['torsion_dipole_gradient']=electronic['electric_gradient_cartesian']@rotor_tangent(data[1]['coordinates_bohr'],plan);np.savez(fields,**values);print('Native field and optical derivatives prepared',flush=True)
    values=np.load(fields);bath_path=a.output/'bath-bank.npz'
    if not bath_path.exists():
        model=load_model(a.root/'torsion-path-emission-44/bath-model.npz');c=np.r_[1.,model.transition_dipole_au-values['mu']];g=np.vstack([np.zeros((1,88)),model.transition_gradient_dimensionless_au]);forms=np.zeros((5,4,4));forms[0,0,0]=1;forms[1,1:,1:]=np.eye(3)
        for j in range(3):forms[j+2,0,j+1]=forms[j+2,j+1,0]=1
        z=harmonic_operator_spectrum(model,c,forms,gradients=g,method='TD',kind='emission',temperature_K=298.15,time_step_fs=.25,time_points=len(times),gaussian_sigma_cm=100.,backend='cpp',native_executable=a.executable);bare=z['correlations']*np.exp(1j*z['origin_cm']*PHASE_PER_CM_FS*times);np.savez(bath_path,correlations=bare,origin=z['origin_cm'],times=times,sum_rules=z['sum_rules']);print('Shared C++ five-form optical bank completed',flush=True)
    report['torsion_dipole_gradient_au_per_rad']=values['torsion_dipole_gradient'].tolist();(a.output/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
