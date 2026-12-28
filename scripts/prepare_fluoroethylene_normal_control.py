"""Polynomial quadrature control of the unchanged normal-coordinate operator.

The acquired PES/DMS remain exact source polynomials. Only the kinetic
metric and its already-present density scalar are fitted as a reference;
the full pointwise operator residual is retained by the production owner.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from full_metric_benchmark_common import require_compute_host,product_configurations
from fluoroethylene_polyspherical_field import NativeFluoroethyleneField
from matrix_dvr.analytic_bath import polynomial_basis,fit_weighted_feature_subspace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--field',default='curvilinear_fit_derivative_only_tracecal4')
    p.add_argument('--power',type=int,default=15)
    p.add_argument('--seed',type=int,default=20261121)
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    field=NativeFluoroethyleneField(a.campaign,a.field)
    powers=product_configurations([7]*12,6)
    powers=powers[(powers.sum(axis=1)<=4)|(np.count_nonzero(powers,axis=1)<=3)]
    identity=dict(field_sha256=hashlib.sha256((a.campaign/f'field_{a.field}.npz').read_bytes()).hexdigest(),
        geometry_sha256=hashlib.sha256((a.campaign/'reference.json').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        kinetic_sha256=hashlib.sha256(Path(inspect.getfile(type(field.kinetic))).read_bytes()).hexdigest(),
        power=a.power,seed=a.seed,features=len(powers),degree=6,
        support_policy='all degree<=4; support<=3 for degrees5/6',
        representation='same exact operator; flat measure, curvilinear normals, Eckart frame',
        fit_role='quadrature control only; physical residual mandatory',new_qm_jobs=0)
    ident=a.output/'identity.json'
    if ident.exists() and json.loads(ident.read_text())!=identity:
        raise ValueError('preserve previous control identity')
    ident.write_text(json.dumps(identity,indent=2)+'\n')
    cache=a.output/'control.npz'
    if cache.exists():
        print('RESUMED_COMPLETED_CONTROL',flush=True);return
    t0=time.monotonic()
    parity=np.array(field.source.record['mode_reflection_characters'])
    chars=np.r_[parity,[-1,-1,1]]
    iu=np.triu_indices(15)
    output_chars=np.r_[chars[iu[0]]*chars[iu[1]],1]
    feature_chars=np.prod(parity[None]**powers,axis=1)
    u=qmc.Sobol(12,scramble=True,seed=a.seed).random_base2(a.power-1)
    base=ndtri(np.clip(u,1e-12,1-1e-12))
    points=np.vstack((base,base*parity))
    def evaluate(points):
        values=[]
        for first in range(0,len(points),256):
            q=points[first:first+256];f=field.normal_flat_field(q)
            values.append(np.column_stack((f.metric_cm[:,iu[0],iu[1]],
                f.potential_cm-field.source.potential(q))))
        return np.vstack(values)
    values_file=a.output/'pilot_values.npz'
    if values_file.exists():
        saved=np.load(values_file);values=saved['values']
        np.testing.assert_array_equal(saved['points'],points)
        print('RESUMED_PILOT_FIELD',flush=True)
    else:
        values=evaluate(points)
        np.savez(values_file,points=points,values=values)
    print('FIELD_POINTS',len(points),'FEATURES',len(powers),'seconds',time.monotonic()-t0,flush=True)
    features=polynomial_basis(points,powers,np.ones(12))
    coefficients=np.zeros((len(powers),len(output_chars)));ranks={}
    for sign in (1,-1):
        rows=np.flatnonzero(feature_chars==sign);cols=np.flatnonzero(output_chars==sign)
        matrix=features[:,rows];scale=np.linalg.norm(matrix,axis=0)
        c,report=fit_weighted_feature_subspace(matrix/scale,values[:,cols],np.ones(len(points)),rcond=1e-12)
        coefficients[np.ix_(rows,cols)]=c/scale[:,None]
        ranks[str(sign)]=dict(rank=report['rank'],features=len(rows),
                             condition=float(report['singular_values'][0]/report['singular_values'][-1]))
        print('FIT_SECTOR',sign,ranks[str(sign)],'seconds',time.monotonic()-t0,flush=True)
    check=ndtri(np.clip(qmc.Sobol(12,scramble=True,seed=a.seed+1).random_base2(10),1e-12,1-1e-12))
    residual=evaluate(check)-polynomial_basis(check,powers,np.ones(12))@coefficients
    np.savez(cache,powers=powers,coefficients=coefficients,metric_upper_i=iu[0],metric_upper_j=iu[1],
        potential_powers=field.source.potential.powers,potential_coefficients=field.source.potential.coefficients,
        dipole_powers=field.source.dipole.powers,dipole_coefficients=field.source.dipole.coefficients)
    report=dict(host=host,identity=identity,ranks=ranks,
        heldout_rms=np.sqrt(np.mean(residual**2,axis=0)).tolist(),
        heldout_max=np.max(abs(residual),axis=0).tolist(),seconds=time.monotonic()-t0,
        physical_operator_approximated=False,reference_residual_must_be_integrated=True,
        molecular_intensity_accepted=False)
    (a.output/'fit_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CONTROL_READY','max metric RMS',np.max(np.sqrt(np.mean(residual[:,:-1]**2,axis=0))),
        'scalar RMS',np.sqrt(np.mean(residual[:,-1]**2)),flush=True)


if __name__=='__main__':main()
