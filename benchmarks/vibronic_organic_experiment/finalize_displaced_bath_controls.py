"""Collect finite response and displaced-fiber convergence controls."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from scipy.integrate import trapezoid


def profile_difference(first,second):
    a=np.loadtxt(first,skiprows=1);b=np.loadtxt(second,skiprows=1)
    if not np.array_equal(a[:,0],b[:,0]):raise ValueError('Identical photon grids required')
    x=a[:,0];a=a[:,1]/trapezoid(a[:,1],x);b=b[:,1]/trapezoid(b[:,1],x)
    row=dict(L1=float(trapezoid(abs(a-b),x)),peak_normalized_difference=float(abs(a-b).max()/b.max()),centroid_change_cm=float(trapezoid(x*(a-b),x)))
    row['passed']=row['L1']<=.01 and row['peak_normalized_difference']<=.01 and abs(row['centroid_change_cm'])<=5.
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    explicit=a.root/'torsion-explicit-bath-44';optical=a.root/'torsion-displaced-overlaps-44'
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,variational_temperature_K=0.,optical_temperature_K=298.15,variational_cases=[],optical_controls={})
    arrays={}
    for state,modes in ((0,'5'),(0,'5_28'),(1,'4'),(1,'4_21')):
        final=np.load(explicit/f'S{state}-m{modes}-a512-q14.npz');lower=np.load(explicit/f'S{state}-m{modes}-a384-q14.npz')
        cap10=np.load(explicit/f'S{state}-m{modes}-a256-q10.npz');cap14=np.load(explicit/f'S{state}-m{modes}-a256-q14.npz')
        e=final['energies_cm'];f=lower['energies_cm'];ea=final['adiabatic_energies_cm'];d10=cap10['energies_cm'];d14=cap14['energies_cm']
        row=dict(state=f'S{state}',explicit_modes=final['explicit_modes'].tolist(),frequencies_cm=final['frequencies_cm'].tolist(),active_count=512,maximum_total_quanta=14,ground_basis_change_cm=float(e[0]-f[0]),maximum_excitation_basis_change_cm=float(max(abs(e-e[0]-f+f[0]))),ground_quanta_change_cm=float(d14[0]-d10[0]),maximum_excitation_quanta_change_cm=float(max(abs(d14-d14[0]-d10+d10[0]))),adiabatic_ground_difference_cm=float(e[0]-ea[0]),maximum_24_excitation_adiabatic_difference_cm=float(max(abs(e-e[0]-ea+ea[0]))),eigen_residual_cm=float(final['residual_cm'].max()))
        row['passed']=max(abs(row['ground_basis_change_cm']),row['maximum_excitation_basis_change_cm'],abs(row['ground_quanta_change_cm']),row['maximum_excitation_quanta_change_cm'])<=1. and row['eigen_residual_cm']<=1e-5
        report['variational_cases'].append(row)
        for key,value in dict(final=e,basis384=f,adiabatic=ea,cap10=d10,cap14=d14).items():arrays[f'S{state}_m{modes}_{key}']=value
    checks=[('interpolation13_vs17','order13-pop1e-07-bin1.tsv','order17-pop1e-07-bin1.tsv'),('interpolation13_vs17_basis61','order13-pop1e-07-bin1-basis61.tsv','order17-pop1e-07-bin1-basis61.tsv'),('sine_basis51_vs61','order17-pop1e-07-bin1.tsv','order17-pop1e-07-bin1-basis61.tsv'),('energy_bin1_vs_half','order13-pop1e-07-bin1.tsv','order13-pop1e-07-bin0.5.tsv')]
    for label,first,second in checks:report['optical_controls'][label]=profile_difference(optical/first,optical/second)
    report['optical_sum_rule']=json.loads((optical/'order17-pop1e-07-bin1-basis61.json').read_text())
    report['independent_gaussian_quadrature']=json.loads((a.root/'displaced-kernel-quadrature.json').read_text())
    report['zero_displacement_recovery']=json.loads((a.root/'displaced-kernel-zero-control.json').read_text())
    report['passed']=all(x['passed'] for x in report['variational_cases']) and all(x['passed'] for x in report['optical_controls'].values()) and report['independent_gaussian_quadrature']['passed']
    np.savez(optical/'low-level-controls.npz',**arrays)
    (optical/'qualification-summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('A fixed convergence gate failed')

if __name__=='__main__':main()
