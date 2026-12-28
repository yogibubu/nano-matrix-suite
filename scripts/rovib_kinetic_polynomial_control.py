"""Exact polynomial kinetic reference; actual metric remains nonpolynomial."""
import numpy as np
from matrix_trinity import RovibPointField
from rovib_polynomial_control import PolynomialControl,polynomial_matrix


class CoefficientPolynomial:
    def __init__(self,terms):
        keys=sorted(terms);self.powers=np.array(keys,int);self.coefficients=np.array([terms[key] for key in keys])
        self.components=self.coefficients.shape[1:]
    def __call__(self,q):
        values=np.prod(np.asarray(q)[:,None,:]**self.powers[None,:,:],axis=2)
        return np.tensordot(values,self.coefficients,axes=(1,0))


def kinetic_polynomial_matrix(polynomial,ell0,blocks,rows,ell1=None):
    size,dimension=rows.shape;moments={};local={}
    affine=ell1 is not None and np.any(ell1)
    vector_terms={};scalar_terms={}
    if affine:
        for powers,coefficient in zip(polynomial.powers,polynomial.coefficients):
            for k in range(dimension):
                p=powers.copy();p[k]+=1;key=tuple(p)
                vector_terms.setdefault(key,np.zeros(dimension))
                vector_terms[key]+=coefficient@ell1[:,k]
        for powers,coefficient in vector_terms.items():
            for k in range(dimension):
                p=np.array(powers);p[k]+=1;key=tuple(p)
                scalar_terms[key]=scalar_terms.get(key,0.)+.125*(ell1[:,k]@coefficient)
    for mode,block in enumerate(blocks):
        x=block.coordinates[:,0];b=block.values
        a=block.derivatives[:,0]-.5*ell0[mode]*b
        for power in range(int(polynomial.powers.max())+2):
            xp=x[:,None]**int(power)
            moments[mode,int(power)]=(b.T@(xp*b),a.T@(xp*b),b.T@(xp*a),a.T@(xp*a))
    for powers,coefficient in zip(polynomial.powers,polynomial.coefficients):
        support_q=set(np.flatnonzero(powers))
        for i in range(dimension):
            for j in range(i+1):
                value=coefficient[i,j]
                if value==0:continue
                support=tuple(sorted(support_q|{i,j}))
                if support not in local:
                    states,inverse=np.unique(rows[:,support],axis=0,return_inverse=True)
                    local[support]=(states,inverse,np.zeros((len(states),len(states))))
                states,inverse,operator=local[support];small=np.ones(operator.shape)
                for axis,mode in enumerate(support):
                    kind=3 if i==j==mode else 1 if i==mode else 2 if j==mode else 0
                    ids=states[:,axis]
                    small*=moments[mode,int(powers[mode])][kind][np.ix_(ids,ids)]
                operator+=.5*value*(small if i==j else small+small.T)
    if affine:
        for powers,coefficient in vector_terms.items():
            for i in range(dimension):
                if coefficient[i]==0:continue
                support=tuple(sorted(set(np.flatnonzero(powers))|{i}))
                if support not in local:
                    states,inverse=np.unique(rows[:,support],axis=0,return_inverse=True)
                    local[support]=(states,inverse,np.zeros((len(states),len(states))))
                states,inverse,operator=local[support];small=np.ones(operator.shape)
                for axis,mode in enumerate(support):
                    ids=states[:,axis];kind=1 if mode==i else 0
                    small*=moments[mode,int(powers[mode])][kind][np.ix_(ids,ids)]
                operator-=.25*coefficient[i]*(small+small.T)
    result=np.zeros((size,size))
    for support,(states,inverse,operator) in local.items():
        spectators=[i for i in range(dimension) if i not in support];groups={}
        for index,row in enumerate(rows):groups.setdefault(tuple(row[spectators]),[]).append(index)
        for indices in groups.values():
            indices=np.array(indices,int);ids=inverse[indices]
            result[np.ix_(indices,indices)]+=operator[np.ix_(ids,ids)]
    if affine:result+=polynomial_matrix(CoefficientPolynomial(scalar_terms),blocks,rows)
    return result


class KineticPolynomialControl(PolynomialControl):
    def __init__(self,field,blocks,rows,potential,dipole,metric,ell0,ell1=None):
        self.field=field;self.potential=potential;self.dipole=dipole;self.metric=metric
        self.ell0=np.array(ell0);self.n=rows.shape[1]
        self.ell1=np.zeros((self.n,self.n)) if ell1 is None else np.asarray(ell1)
        point=field(np.zeros((1,self.n)));self.coordinate_id=point.coordinate_id
        self.rot0=point.metric_cm[0,self.n:,self.n:]
        self.matrix=polynomial_matrix(dipole,blocks,rows)
        self.hamiltonian=polynomial_matrix(potential,blocks,rows)+kinetic_polynomial_matrix(metric,ell0,blocks,rows,self.ell1)
    def reference_field(self,q):
        g=np.zeros((len(q),self.n+3,self.n+3));g[:,:self.n,:self.n]=self.metric(q)
        g[:,self.n:,self.n:]=self.rot0
        return RovibPointField(g,self.ell0+q@self.ell1.T,self.potential(q),np.zeros((len(q),3)),
            self.coordinate_id,'exact quadratic-metric/affine-density-gradient polynomial control; not the physical Hamiltonian truncation')
