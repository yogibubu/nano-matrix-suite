"""Check reflection symmetry of isotope ground-state probability measures."""
import json,os
import numpy as np
from fit_three_hydrogen_surface import BASE,save


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical audit only')
    case=os.environ.get('FAM_PARITY_GRID_CASE','Sbig_k4');out=BASE/'adiabatic_3D';rows={}
    for label in ('parent','13C','15N','D_syn','D_anti'):
        source=out/'isotopes'/label/case
        if json.loads((source/'status.json').read_text())['stage']!='diagnostic_complete':raise ValueError('Incomplete isotope grid')
        values=np.load(source/'ground_probability.npz');q=values['q'];p=values['probability']
        if q.shape!=(len(p),3) or np.min(p)<0 or not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
            raise ValueError('Invalid ground-state probability measure')
        pairing=float(np.max(abs(q+q[::-1])));normalization=float(abs(p.sum()-1))
        asymmetry=float(np.max(abs(p-p[::-1])));mean=p@q
        covariance=np.einsum('g,gi,gj->ij',p,q-mean,q-mean)
        passed=pairing<1e-12 and normalization<1e-12 and asymmetry<1e-9 and max(abs(mean))<1e-7
        rows[label]=dict(passed=bool(passed),coordinate_pairing_error=pairing,normalization_error=normalization,
            maximum_reflected_probability_difference=asymmetry,mean_odd_coordinates=mean.tolist(),coordinate_covariance=covariance.tolist())
    report=dict(grid_case=case,rows=rows,passed=all(r['passed'] for r in rows.values()),new_QM_jobs=0,
        scope='Combined reflection of all three odd coordinates; coupled coordinates are not constrained to equal amplitudes. Even quantum ground state and planar equilibrium are distinct statements.')
    save(out/f'parity_{case}.json',report)
    print(json.dumps(dict(grid_case=case,passed=report['passed'],maximum_mean_odd_coordinate=max(max(abs(np.array(r['mean_odd_coordinates']))) for r in rows.values()))))
    if not report['passed']:raise ValueError('Ground-state reflection audit failed')


if __name__=='__main__':main()
