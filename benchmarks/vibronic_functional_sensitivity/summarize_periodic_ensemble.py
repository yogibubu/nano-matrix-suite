"""Quantify frozen representation spread separately from nuclear basis errors."""
import argparse,json,socket
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from summarize_periodic_sensitivity import profile_control


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('ensemble','selection','reference','experiment','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--absorption-shift-cm',type=float,required=True);p.add_argument('--expected-host',required=True);a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(exist_ok=True,parents=True);plan=json.loads((a.ensemble/'plan.json').read_text());selection=json.loads(a.selection.read_text())
    raw=json.loads(a.experiment.read_text());x=np.array(raw['wavelength_nm'],float);ex=np.array(raw['value'],float);keep=(x>=300)&(x<=410);x=x[keep];ex=ex[keep]/max(ex[keep])
    reference=np.loadtxt(a.reference,skiprows=1)
    def optical(d):
        y=np.interp(1e7/x-a.absorption_shift_cm,d[:,0],d[:,1],left=0,right=0)*(1e7/x)**5/1e7
        return y/max(y)
    rows=[x,ex,optical(reference)];profiles=[];report=dict(host=socket.getfqdn(),new_electronic_jobs=0,indices=plan['indices'],temperature_K=298.15,
        sigma_cm=100.,absorption_shift_cm=a.absorption_shift_cm,electronic_gap_change_cm=0.,
        scope='Training/landscape-selected field representation sensitivity, with a fixed harmonic bath/operator; not an independent force-field validation or a statistical confidence interval.',cases={})
    for index in plan['indices']:
        folder=a.ensemble/f'field{index}';previous=np.loadtxt(folder/'emission-basis41.tsv',skiprows=1);current=np.loadtxt(folder/'emission-basis51.tsv',skiprows=1);y=optical(current);rows.append(y);profiles.append(y)
        z=np.load(folder/'S1-basis51.npz');energies=z['energies_cm'][:24];np.savez(a.output/f'field{index}-low-levels.npz',energies_cm=energies)
        f=selection['fields'][str(index)];c=selection['candidates'][index]
        shoulder=(x>=318)&(x<=328);main=(x>=332)&(x<=345)
        report['cases'][str(index)]=dict(parameters=c['parameters'],training_energy_max_cm=c['maximum_training_energy_error'],training_gradient_max_cm_per_rad=c['maximum_training_gradient_error'],
            basis_control=profile_control(previous,current),difference_from_previous_representation=profile_control(reference,current),
            maximum_nm=float(x[np.argmax(y)]),peak_normalized_RMS=float(np.sqrt(np.mean((y-ex)**2))),
            shoulder_main_ratio=float(trapezoid(y[shoulder],x[shoulder])/trapezoid(y[main],x[main])),lowest_torsional_splitting_cm=float(energies[1]-energies[0]),
            external_energy_max_cm=max(abs(r['energy_error_cm']) for r in f['controls']),external_gradient_max_cm_per_rad=max(abs(v) for r in f['controls'] for v in r['gradient_errors_cm_per_rad']))
    stack=np.array(profiles);report['representation_envelope']=dict(maximum_peak_normalized_spread=float(np.max(np.ptp(stack,axis=0))),
        maximum_range_nm=[min(r['maximum_nm'] for r in report['cases'].values()),max(r['maximum_nm'] for r in report['cases'].values())],
        lowest_splitting_range_cm=[min(r['lowest_torsional_splitting_cm'] for r in report['cases'].values()),max(r['lowest_torsional_splitting_cm'] for r in report['cases'].values())])
    np.savetxt(a.output/'representation-envelope.tsv',np.array(rows).T,header='wavelength_nm experiment previous_CAM '+ ' '.join('field'+str(i) for i in plan['indices']))
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
