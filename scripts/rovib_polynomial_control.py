"""Exact finite-modal PES/DMS polynomial controls for nonpolynomial kinetics.

Reference operators are subtracted at points and added as exact modal
matrices. This changes the quadrature variance, never the physical model.
"""
from pathlib import Path
import hashlib
import inspect
import json
import numpy as np
from matrix_trinity import RovibPointField
from matrix_trinity.reference_consistent_composite import pullback_potential_jet
from fluoroethylene_field import SparsePolynomial


def polynomial_matrix(polynomial,blocks,rows):
    """Sparse spectator grouping avoids a dense N**2 loop per monomial."""
    size,dimension=rows.shape
    result=np.zeros(polynomial.components+(size,size));groups={};moments={}
    for mode,block in enumerate(blocks):
        x=block.coordinates[:,0];b=block.values
        for power in np.unique(polynomial.powers[:,mode]):
            moments[mode,int(power)]=b.T@(x[:,None]**int(power)*b)
    for powers,coefficient in zip(polynomial.powers,polynomial.coefficients):
        support=tuple(np.flatnonzero(powers));spectators=[i for i in range(dimension) if i not in support]
        if support not in groups:
            table={}
            for index,row in enumerate(rows):table.setdefault(tuple(row[spectators]),[]).append(index)
            groups[support]=[np.array(indices,int) for indices in table.values()]
        for indices in groups[support]:
            small=np.ones((len(indices),len(indices)))
            for mode in support:
                levels=rows[indices,mode]
                small*=moments[mode,int(powers[mode])][np.ix_(levels,levels)]
            result[...,indices[:,None],indices[None,:]]+=coefficient[...,None,None]*small
    return result


def native_polynomials(campaign,field,label):
    root=Path(campaign);source=np.load(root/f'field_{label}.npz')
    if field.polynomial_chart!='curvilinear':
        raise ValueError('this control currently expects the qualified curvilinear polynomial source')
    potential=[np.array(0.)]+[source[f'force{i}_cm'] for i in range(1,5)]
    dipole=[source[f'dipole{i}_debye'] for i in range(4)]
    if field.chart=='curvilinear':return SparsePolynomial(potential),SparsePolynomial(dipole)
    from fit_curvilinear_fluoroethylene import inverse_torch
    owners=[Path(__file__),Path(inspect.getfile(inverse_torch)),Path(inspect.getfile(type(field.geometry))),Path(inspect.getfile(pullback_potential_jet))]
    fingerprints={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in owners}
    signature=hashlib.sha256((root/f'field_{label}.npz').read_bytes()+(root/'reference.json').read_bytes()+json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
    cache=root/'rectilinear_taylor_control.npz';receipt=root/'rectilinear_taylor_control.json'
    if cache.exists():
        record=json.loads(receipt.read_text())
        if record['source_sha256']!=signature:raise ValueError('native control checkpoint differs; preserve and inspect before replacement')
        data=np.load(cache)
        return SparsePolynomial([data[f'F{i}'] for i in range(5)]),SparsePolynomial([data[f'D{i}'] for i in range(4)])
    # The invariant inverse has no differentiated SVD/rotation. The full
    # registered potential pullback includes F1 contracted with map order 4.
    import torch
    from torch.func import jacfwd
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    inverse=inverse_torch(field.geometry);zero=torch.zeros(12);maps=[];derivative=inverse
    for degree in range(1,5):
        derivative=jacfwd(derivative);maps.append(derivative(zero).detach().numpy())
    pulled=pullback_potential_jet(potential,maps)
    pulled_d=[]
    for component in range(3):
        full=[value[component] for value in dipole]+[np.zeros((12,)*4)]
        pulled_d.append(pullback_potential_jet(full,maps)[:4])
    dp=[np.stack([pulled_d[a][i] for a in range(3)]) for i in range(4)]
    np.savez_compressed(cache,**{f'F{i}':value for i,value in enumerate(pulled)},**{f'D{i}':value for i,value in enumerate(dp)})
    receipt.write_text(json.dumps(dict(source_sha256=signature,
        implementation_sha256=fingerprints,
        pullback_owner='matrix_trinity.reference_consistent_composite.pullback_potential_jet',
        coordinate_map='rotation-invariant inverse valence chart, derivatives 1 through 4',
        source_force_fourth_map_contraction_retained=True,electronic_evaluations=0),indent=2)+'\n')
    return SparsePolynomial(pulled),SparsePolynomial(dp)


class PolynomialControl:
    def __init__(self,field,blocks,rows,reference,reference_matrix,potential,dipole):
        self.field=field;self.reference=reference;self.potential=potential;self.dipole=dipole
        self.matrix=polynomial_matrix(dipole,blocks,rows)
        self.hamiltonian=reference_matrix(rows)+polynomial_matrix(potential,blocks,rows)
        # Remove the exact one-mode-cut potential already included in the
        # modal reference, leaving its full nonpolynomial cut kinetic terms.
        n=rows.shape[1];v0=float(field(np.zeros((1,n))).potential_cm[0])
        self.hamiltonian+=(n-1)*v0*np.eye(len(rows))
        for mode,block in enumerate(blocks):
            q=np.zeros((len(block.values),n));q[:,mode]=block.coordinates[:,0]
            values=field(q).potential_cm;small=block.values.T@(values[:,None]*block.values)
            mask=np.ones((len(rows),len(rows)),bool)
            for k in range(n):
                if k!=mode:mask &= rows[:,None,k]==rows[None,:,k]
            ids=rows[:,mode];self.hamiltonian-=small[np.ix_(ids,ids)]*mask
    def __call__(self,q):
        f=self.field(q)
        return RovibPointField(f.metric_cm,f.log_density_gradient,f.potential_cm,
            f.dipole_debye-self.dipole(q),f.coordinate_id,f.provenance+'; exact polynomial dipole control residual')
    def reference_field(self,q):
        f=self.reference(q)
        return RovibPointField(f.metric_cm,f.log_density_gradient,self.potential(q),
            np.zeros((len(q),3)),f.coordinate_id,f.provenance+'; exact native polynomial PES control')
