"""Check measured mixed Hessians and saved all-mode conditional VCI states."""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive,primitive_b_matrix
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath
from matrix_dvr.sine_galerkin import sine_product_quadrature

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-version',choices=('v2','v4'),default='v4')
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    fit=ROOT/('complete-conditional-bath-'+args.fit_version);out=fit/'variational-v1'
    out.mkdir(exist_ok=True)
    z=np.load(fit/'observations.npz');data=np.load(ROOT/'finite-observations.npz')
    bath=PeriodicResponseQuadraticBath.from_dict(json.loads((fit/'bath-field.json').read_text()))
    fields=bath.evaluate(z['angles_radian'][:,None]);D=z['transform_angstrom'];origin=z['origin_angstrom']
    provenance=json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    slope=np.array([primitive_b_matrix([primitive],origin+t*D[:,0].reshape(origin.shape))[0]@D[:,0] for t in z['t']])
    measured=np.einsum('ia,pij,jb->pab',D/.529177210903,data['hessian_hartree_per_bohr2'],D/.529177210903)*219474.6313705
    predicted=measured.copy();predicted[:,1:,1:]=fields['hessian']
    predicted[:,1:,0]=predicted[:,0,1:]=fields['force_first'][:,:,0]*slope[:,None]
    mixed=np.max(abs(predicted[:,1:,0]-measured[:,1:,0]),axis=1)
    metric=np.load(fit/'conditional-reference.npz')['kinetic_cm'][0,:27,:27]
    e,u=np.linalg.eigh(metric);root=(u*np.sqrt(e))@u.T
    frequencies=[np.sqrt(np.linalg.eigvalsh(root@h@root)) for h in (measured[0],predicted[0])]
    report=dict(host=socket.getfqdn(),mixed_hessian_error_by_observation_cm=mixed.tolist(),
        minimum_geometry_maximum_frequency_error_cm=float(max(abs(frequencies[1]-frequencies[0]))),
        qualification_scope='Known scalar Htt held fixed; transverse fitted H and its mixed derivatives checked',
        checkpoints=[])
    rule=sine_product_quadrature([[-3.5,3.5]],[96],[256]);t=rule['points'][:,0]
    for path in sorted(out.glob('active*-bath*.npz')):
        checkpoint=np.load(path);core=checkpoint['inversion_basis'];vectors=checkpoint['vectors']
        waves=(rule['values']@core)@vectors.reshape(len(core.T),-1)
        probability=np.sum(abs(waves.reshape(len(t),len(checkpoint['bath_occupations']),4))**2,axis=1)
        report['checkpoints'].append(dict(name=path.stem,
            maximum_norm_error=float(max(abs(probability.sum(axis=0)-1))),
            outer_ten_percent_probability=probability[abs(t)>3.15].sum(axis=0).tolist(),
            outside_measured_envelope_probability=probability[abs(t)>1.5].sum(axis=0).tolist()))
    (out/'checkpoint-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
