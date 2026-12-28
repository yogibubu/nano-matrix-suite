"""Dimension-independent exact finite-rule one-/two-mode dipole control."""
import numpy as np
from matrix_trinity import RovibPointField


class PairDipoleControl:
    def __init__(self,field,axes,blocks,rows):
        self.field=field;self.axes=axes;self.n=len(blocks);self.one=[];self.pairs=[]
        self.d0=field.dipole_values(np.zeros((1,self.n)))[0]
        size=len(rows);self.matrix=self.d0[:,None,None]*np.eye(size)
        for i,(x,_,_) in enumerate(axes):
            q=np.zeros((len(x),self.n));q[:,i]=x
            delta=field.dipole_values(q)-self.d0;self.one.append(delta)
            mask=np.ones((size,size),bool)
            for k in range(self.n):
                if k!=i:mask &= rows[:,None,k]==rows[None,:,k]
            u=blocks[i].values;ids=rows[:,i]
            for a in range(3):
                small=u.T@(delta[:,a,None]*u)
                self.matrix[a]+=small[np.ix_(ids,ids)]*mask
        for i in range(self.n):
            for j in range(i):
                xi,xj=axes[i][0],axes[j][0]
                q=np.zeros((len(xi),len(xj),self.n));q[:,:,i]=xi[:,None];q[:,:,j]=xj[None,:]
                delta=field.dipole_values(q.reshape(-1,self.n)).reshape(len(xi),len(xj),3)
                delta-=self.d0+self.one[i][:,None,:]+self.one[j][None,:,:]
                self.pairs.append((i,j,delta))
                mask=np.ones((size,size),bool)
                for k in range(self.n):
                    if k not in (i,j):mask &= rows[:,None,k]==rows[None,:,k]
                u=np.kron(blocks[i].values,blocks[j].values)
                ids=rows[:,i]*blocks[j].values.shape[1]+rows[:,j]
                for a in range(3):
                    small=u.T@(delta[:,:,a].reshape(-1,1)*u)
                    self.matrix[a]+=small[np.ix_(ids,ids)]*mask
    def values(self,q):
        ids=[];value=np.broadcast_to(self.d0,(len(q),3)).copy()
        for i,(x,_,_) in enumerate(self.axes):
            index=np.clip(np.searchsorted(x,q[:,i]),0,len(x)-1)
            if np.max(abs(x[index]-q[:,i]))>1e-12:raise ValueError('dipole control requested outside its finite quadrature rule')
            ids.append(index);value+=self.one[i][index]
        for i,j,delta in self.pairs:value+=delta[ids[i],ids[j]]
        return value
    def __call__(self,q):
        f=self.field(q)
        return RovibPointField(f.metric_cm,f.log_density_gradient,f.potential_cm,
            f.dipole_debye-self.values(q),f.coordinate_id,f.provenance+'; exact pair-dipole control residual')
