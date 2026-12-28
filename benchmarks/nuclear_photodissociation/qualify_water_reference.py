"""Independent value audit of the downloadable water four-state reference.

This benchmark retains the provider's explicit coordinate restrictions and
compares with its original Fortran routines; it does not repair the field.
Parameter files are external data and are not redistributed with this script.
"""
import json
from pathlib import Path
import numpy as np
from matrix_architect.dense_operator_network import DenseOperatorNetwork


def descriptors(r1, r2, cosine, *, morse=False):
    r1, r2, cosine = np.broadcast_arrays(r1, r2, cosine)
    hh = np.sqrt(r1*r1+r2*r2-2*r1*r2*cosine)
    if morse:
        r1, r2, hh = np.exp(-r1/2), np.exp(-r2/2), np.exp(-hh/2)
    return np.stack(((r1+r2)/2, r1*r2, hh), axis=-1)


class WaterReference:
    """Benchmark-specific physical maps; energies eV, lengths bohr."""
    def __init__(self, directory):
        directory = Path(directory)
        self.energy = DenseOperatorNetwork.from_fortran_padded(directory/'Wenergy.txt', (3,40,40,40,10), ('tanh','tanh','tanh','linear'), padding=40)
        self.dipoles = [DenseOperatorNetwork.from_fortran_padded(directory/name, (3,15,15,2), ('tanh','tanh','linear'), padding=15)
                        for name in ('Wdiplexb.txt','Wdiplexd.txt')]

    def matrix(self, r1, r2, cosine):
        r1, r2, cosine = np.broadcast_arrays(np.asarray(r1,float),np.asarray(r2,float),np.asarray(cosine,float))
        if np.any(r1<=0) or np.any(r2<=0) or np.any(abs(cosine)>1):
            raise ValueError('Positive bond lengths and physical cosine required')
        wall = (r1<1.2)|(r2<1.2)|(np.sqrt(r1*r1+r2*r2-2*r1*r2*cosine)<.5)
        a=np.minimum(r1,np.where(r1>r2,16.,3.6));b=np.minimum(r2,np.where(r1>r2,3.6,16.))
        values=self.energy(descriptors(a,b,cosine))
        h=np.zeros(values.shape[:-1]+(4,4));k=0
        for i in range(4):
            for j in range(i,4):
                factor=1. if i==j else np.sqrt(1-cosine*cosine)*((a-b) if j==3 else 1.)
                h[...,i,j]=h[...,j,i]=values[...,k]*factor;k+=1
        h+=np.eye(4)*.02356633048831298
        return np.where(wall[...,None,None],40.*np.eye(4),h)

    def transition_moments(self,r1,r2,cosine):
        # The provider's default-real 2.1 literal is converted to double here.
        bound=float(np.float32(2.1));a=np.minimum(r1,bound);b=np.minimum(r2,bound)
        values=np.stack([n(descriptors(a,b,cosine,morse=True)) for n in self.dipoles],axis=-2)
        values[...,1]*=(np.asarray(a)-np.asarray(b))[...,None]
        return values


def main():
    m=WaterReference('.')
    points=np.loadtxt('reference_points.txt');r1,r2,c=points.T
    h=m.matrix(r1,r2,c);e=np.linalg.eigvalsh(h);d=m.transition_moments(r1,r2,c)
    reference=np.loadtxt('fortran_reference.txt')
    expected=np.concatenate((h.reshape(len(points),16),e,d.reshape(len(points),4)),axis=1)
    difference=float(np.max(abs(reference-expected)))
    swapped=m.matrix(r2,r1,c)
    permutation_error=float(np.max(abs(np.linalg.eigvalsh(swapped)-e)))
    report=dict(status='passed' if difference<1e-9 else 'failed',maximum_original_difference=difference,
                permutation_eigenvalue_difference_eV=permutation_error,
                point_count=len(points),eigenvalues_eV=e.tolist(),
                lengths='bohr',energies='eV; divide by 27.21138 as in original caller',
                supports_dipoles=('XB','XD'),original_domain_restrictions_preserved=True,
                physical_domain_assessed=False,source_grid_available=False,
                physical_production_accepted=False,
                parameter_sha256=[m.energy.source_sha256]+[x.source_sha256 for x in m.dipoles])
    Path('water_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if difference>=1e-9:raise AssertionError('Independent and original surface values differ')

if __name__=='__main__':main()
