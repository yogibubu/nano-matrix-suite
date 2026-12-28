"""Self-contained conservative energy/gradient interpolation for capture.

Only NumPy and SciPy are used. Local Hermite models can act as independent
surrogates or as teachers for a global neural residual. Cartesian gradients
are derivatives of one scalar surface, including partition-of-unity terms.
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from scipy.linalg import cho_factor,cho_solve

BOHR_ANGSTROM=.529177210903


def _covariance(x,dx,y,dy,lengths,kernel_kind='gaussian'):
    n,k,d=dx.shape;m,l,_=dy.shape
    delta=x[:,None]-y[None]
    precision=1/np.asarray(lengths)**2
    u=delta*precision
    squared=np.sum(delta*u,axis=2)
    if kernel_kind=='gaussian':
        kernel=np.exp(-.5*squared);first=kernel;second=kernel
    elif kernel_kind=='matern32':
        radius=np.sqrt(np.maximum(squared,0.));exponential=np.exp(-np.sqrt(3.)*radius)
        kernel=(1+np.sqrt(3.)*radius)*exponential
        first=3*exponential
        second=np.divide(3*np.sqrt(3.)*exponential,radius,out=np.zeros_like(radius),where=radius>0)
    elif kernel_kind=='matern52':
        radius=np.sqrt(np.maximum(squared,0.));exponential=np.exp(-np.sqrt(5.)*radius)
        kernel=(1+np.sqrt(5.)*radius+5/3*squared)*exponential
        first=5/3*(1+np.sqrt(5.)*radius)*exponential
        second=25/3*exponential
    else:
        raise ValueError('supported conservative covariance kernel required')
    left=np.einsum('nad,nmd->nma',dx,u)
    right=np.einsum('mbd,nmd->nmb',dy,u)
    mixed=(first[:,:,None,None]*np.einsum('nad,mbd,d->nmab',dx,dy,precision)
           -second[:,:,None,None]*left[:,:,:,None]*right[:,:,None,:])
    result=np.empty((n,k+1,m,l+1))
    result[:,0,:,0]=kernel
    result[:,0,:,1:]=first[:,:,None]*right
    result[:,1:,:,0]=(-first[:,:,None]*left).transpose(0,2,1)
    result[:,1:,:,1:]=mixed.transpose(0,2,1,3)
    return result.reshape(n*(k+1),m*(l+1))


def _anchored_covariance(x,dx,y,dy,lengths,rx=None,drx=None,ry=None,dry=None,kernel_kind='gaussian'):
    result=_covariance(x,dx,y,dy,lengths,kernel_kind)
    if rx is not None:result-=_covariance(rx,drx,y,dy,lengths,kernel_kind)
    if ry is not None:result-=_covariance(x,dx,ry,dry,lengths,kernel_kind)
    if rx is not None and ry is not None:result+=_covariance(rx,drx,ry,dry,lengths,kernel_kind)
    return result


@dataclass
class HermitePatch:
    points: np.ndarray
    directions: np.ndarray
    lengths: np.ndarray
    coefficients: np.ndarray
    anchors: np.ndarray | None = None
    anchor_directions: np.ndarray | None = None
    factor: object = None
    regularization: float = 0.
    kernel_kind: str = 'gaussian'

    @classmethod
    def fit(cls,points,energies,derivatives,directions,*,lengths,
            anchors=None,anchor_directions=None,regularization=1e-10,kernel_kind='gaussian'):
        x,e,g,dx=(np.asarray(v,float) for v in (points,energies,derivatives,directions))
        length=np.broadcast_to(np.asarray(lengths,float),(x.shape[1],)).copy()
        if (x.ndim!=2 or len(x)<2 or dx.ndim!=3 or dx.shape[0]!=len(x)
                or dx.shape[2]!=x.shape[1] or e.shape!=(len(x),)
                or g.shape!=dx.shape[:2] or np.any(length<=0)
                or not all(np.all(np.isfinite(v)) for v in (x,e,g,dx,length))
                or not np.isfinite(regularization) or regularization<=0):
            raise ValueError('finite energy and directional-gradient data required')
        rx=drx=None
        if anchors is not None:
            rx,drx=np.asarray(anchors,float),np.asarray(anchor_directions,float)
            if rx.shape!=x.shape or drx.shape!=dx.shape:
                raise ValueError('reference features and their transported derivatives required')
        matrix=_anchored_covariance(x,dx,x,dx,length,rx,drx,rx,drx,kernel_kind)
        matrix=(matrix+matrix.T)/2
        diagonal=np.maximum(np.diag(matrix),1.)
        matrix.flat[::len(matrix)+1]+=regularization*diagonal
        factor=cho_factor(matrix,lower=True,check_finite=False)
        target=np.column_stack((e,g)).ravel()
        coefficients=cho_solve(factor,target,check_finite=False)
        return cls(x,dx,length,coefficients,rx,drx,factor,regularization,kernel_kind)

    def predict(self,points,directions=None,*,anchors=None,anchor_directions=None):
        x=np.asarray(points,float)
        if x.ndim!=2 or x.shape[1]!=self.points.shape[1]:
            raise ValueError('matching finite feature vectors required')
        dx=np.broadcast_to(np.eye(x.shape[1]),(len(x),x.shape[1],x.shape[1])) if directions is None else np.asarray(directions,float)
        if dx.ndim!=3 or dx.shape[0]!=len(x) or dx.shape[2]!=x.shape[1]:
            raise ValueError('feature derivatives required')
        rx=drx=None
        if self.anchors is not None:
            rx,drx=np.asarray(anchors,float),np.asarray(anchor_directions,float)
            if rx.shape!=x.shape or drx.shape!=dx.shape:
                raise ValueError('reference-preserving prediction requires transported reference derivatives')
        covariance=_anchored_covariance(x,dx,self.points,self.directions,self.lengths,
            rx,drx,self.anchors,self.anchor_directions,self.kernel_kind)
        value=(covariance@self.coefficients).reshape(len(x),1+dx.shape[1])
        return value[:,0],value[:,1:]

    def variance(self,points,*,anchors=None):
        if self.factor is None:
            raise ValueError('posterior variance requires the fitted covariance factor')
        x=np.asarray(points,float);dx=np.empty((len(x),0,x.shape[1]))
        rx=None if anchors is None else np.asarray(anchors,float)
        drx=None if rx is None else np.empty((len(x),0,x.shape[1]))
        cov=_anchored_covariance(x,dx,self.points,self.directions,self.lengths,rx,drx,self.anchors,self.anchor_directions,self.kernel_kind)
        diagonal=np.diag(_anchored_covariance(x,dx,x,dx,self.lengths,rx,drx,rx,drx,self.kernel_kind))
        return np.maximum(diagonal-np.sum(cov*cho_solve(self.factor,cov.T,check_finite=False).T,axis=1),0.)

    def to_dict(self):
        return dict(points=self.points.tolist(),directions=self.directions.tolist(),lengths=self.lengths.tolist(),
            coefficients=self.coefficients.tolist(),anchors=None if self.anchors is None else self.anchors.tolist(),
            anchor_directions=None if self.anchor_directions is None else self.anchor_directions.tolist(),regularization=self.regularization,kernel_kind=self.kernel_kind)

    @classmethod
    def from_dict(cls,value):
        arrays={key:None if value[key] is None else np.asarray(value[key],float)
                for key in ('points','directions','lengths','coefficients','anchors','anchor_directions')}
        return cls(**arrays,regularization=value['regularization'],kernel_kind=value.get('kernel_kind','gaussian'))


@dataclass
class LocalHermiteSurface:
    patches: tuple
    centers: np.ndarray
    widths: np.ndarray

    weight_kind: str = 'gaussian'

    def partition(self,points,directions):
        x=np.asarray(points,float);dx=np.asarray(directions,float)
        delta=x[:,None]-self.centers[None]
        if self.weight_kind=='gaussian':
            log_weight=-.5*np.sum((delta/self.widths[None,:,None])**2,axis=2)
            log_weight-=log_weight.max(1,keepdims=True)
            raw=np.exp(log_weight)
            raw_gradient=-raw[:,:,None]*delta/self.widths[None,:,None]**2
        elif self.weight_kind=='compact_c2':
            radius=np.linalg.norm(delta,axis=2)/self.widths[None]
            remaining=np.maximum(1-radius,0.)
            raw=remaining**4*(1+4*radius)
            raw_gradient=-20*remaining[:,:,None]**3*delta/self.widths[None,:,None]**2
        else:
            raise ValueError('unsupported local partition')
        total=raw.sum(1)
        if np.any(total<=0):
            raise ValueError('query outside local fit coverage')
        weight=raw/total[:,None]
        gradient=(raw_gradient-weight[:,:,None]*raw_gradient.sum(1)[:,None])/total[:,None,None]
        return weight,np.einsum('npd,nkd->npk',gradient,dx)

    def predict(self,points,directions=None,*,anchors=None,anchor_directions=None):
        x=np.asarray(points,float)
        dx=np.broadcast_to(np.eye(x.shape[1]),(len(x),x.shape[1],x.shape[1])) if directions is None else np.asarray(directions,float)
        weight,directional_weight=self.partition(x,dx)
        values=[];gradients=[]
        for patch in self.patches:
            e,g=patch.predict(x,dx,anchors=anchors,anchor_directions=anchor_directions)
            values.append(e);gradients.append(g)
        energies=np.stack(values,axis=1)
        derivatives=np.stack(gradients,axis=1)
        return np.sum(weight*energies,axis=1),np.sum(weight[:,:,None]*derivatives+directional_weight*energies[:,:,None],axis=1)

    def to_dict(self):
        return dict(schema='matrix.bane.local_hermite.v1',patches=[p.to_dict() for p in self.patches],
                    centers=self.centers.tolist(),widths=self.widths.tolist(),weight_kind=self.weight_kind)

    @classmethod
    def from_dict(cls,value):
        if value.get('schema')!='matrix.bane.local_hermite.v1':raise ValueError('unsupported local surface')
        return cls(tuple(HermitePatch.from_dict(p) for p in value['patches']),np.asarray(value['centers']),np.asarray(value['widths']),value.get('weight_kind','gaussian'))

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class RigidPoseChart:
    """Six smooth invariant embedding features for five relative rigid DOFs."""
    frame_atoms: tuple
    partner_atoms: tuple

    def features(self,geometries):
        x=np.asarray(geometries)
        o,a,p=self.frame_atoms;b,t=self.partner_atoms
        def unit(v):return v/np.sqrt(np.sum(v*v,axis=-1))[:,None]
        u=unit(x[:,a]-x[:,o]);v=x[:,p]-x[:,o];v=unit(v-u*np.sum(v*u,axis=1)[:,None])
        basis=np.stack((u,v,np.cross(u,v)),axis=1)
        position=x[:,b]-x[:,o];direction=unit(x[:,t]-x[:,b])
        return np.concatenate((np.einsum('nki,ni->nk',basis,position),np.einsum('nki,ni->nk',basis,direction)),axis=1)

    def jets(self,geometries):
        x=np.asarray(geometries,float)
        value=self.features(x)
        jacobian=np.empty((len(x),x.shape[1]*3,6))
        # Complex-step differentiates the smooth chart, not the PES. Norms
        # deliberately use v*v (not conjugation) to preserve analyticity.
        for i in range(x.shape[1]*3):
            displaced=x.astype(complex);displaced.reshape(len(x),-1)[:,i]+=1.e-25j
            jacobian[:,i]=self.features(displaced).imag/1.e-25*BOHR_ANGSTROM
        return value,jacobian


@dataclass
class IntramolecularFF:
    """Compose a capture interaction with isolated-fragment deformation FFs."""
    interaction: object
    fragment_atoms: tuple
    fragment_evaluators: tuple
    reference_energies: tuple
    provenance: tuple

    @classmethod
    def bind(cls,interaction,fragment_atoms,evaluators,reference_geometries,provenance):
        if not (len(fragment_atoms)==len(evaluators)==len(reference_geometries)==len(provenance)):
            raise ValueError('one explicit FF and reference per fragment required')
        if not all(provenance):raise ValueError('FF identities, versions and optimization records required')
        atoms=tuple(tuple(a) for a in fragment_atoms)
        flat=[i for a in atoms for i in a]
        if len(set(flat))!=len(flat):raise ValueError('intramolecular fragments must be disjoint')
        energies=tuple(float(ff.cartesian_energy_gradient(np.asarray(x,float))[0]) for ff,x in zip(evaluators,reference_geometries))
        return cls(interaction,atoms,tuple(evaluators),energies,tuple(provenance))

    def cartesian_energy_gradient(self,coordinates_angstrom):
        x=np.asarray(coordinates_angstrom,float)
        energy,gradient=self.interaction.cartesian_energy_gradient(x)
        gradient=np.array(gradient,float,copy=True)
        for atoms,ff,reference in zip(self.fragment_atoms,self.fragment_evaluators,self.reference_energies):
            e,g=ff.cartesian_energy_gradient(x[np.asarray(atoms)])
            energy+=float(e)-reference
            gradient[np.asarray(atoms)]+=np.asarray(g,float)
        return float(energy),gradient

    def __call__(self,geometries):
        return np.asarray([self.cartesian_energy_gradient(x)[0] for x in geometries])


@dataclass(frozen=True)
class PairDistanceChart:
    pairs: tuple
    inverse: bool = False
    power: int = 1

    @property
    def effective_power(self):
        if self.power not in (-4,-1,1) or (self.inverse and self.power!=1):
            raise ValueError('one declared distance power among R, R^-1 and R^-4 required')
        return -1 if self.inverse else self.power

    def features(self,geometries):
        x=np.asarray(geometries)
        pairs=np.asarray(self.pairs,int)
        delta=x[:,pairs[:,0]]-x[:,pairs[:,1]]
        distance=np.sqrt(np.sum(delta*delta,axis=2))
        return distance**self.effective_power

    def jets(self,geometries):
        x=np.asarray(geometries,float);pairs=np.asarray(self.pairs,int)
        delta=x[:,pairs[:,0]]-x[:,pairs[:,1]]
        distance=np.linalg.norm(delta,axis=2)
        power=self.effective_power;value=distance**power
        vector=delta/distance[:,:,None]
        vector=vector*(power*distance**(power-1))[:,:,None]
        jac=np.zeros((len(x),x.shape[1],3,len(pairs)))
        for k,(left,right) in enumerate(pairs):
            jac[:,left,:,k]+=vector[:,k]*BOHR_ANGSTROM
            jac[:,right,:,k]-=vector[:,k]*BOHR_ANGSTROM
        return value,jac.reshape(len(x),-1,len(pairs))


@dataclass(frozen=True)
class FragmentBodyChart:
    """Relative translation and rotor shape in an automatic monomer frame.

    The noncollinear frame is selected by maximum triangle area in the frozen
    target geometry. All partner atoms are retained; no chemical identity or
    reaction-specific angular coordinate enters the construction.
    """
    fragment_atoms: tuple
    frame_atoms: tuple

    @classmethod
    def from_reference(cls, coordinates, fragment_atoms):
        from itertools import combinations
        x=np.asarray(coordinates,float);a,b=map(tuple,fragment_atoms)
        candidates=list(combinations(a,3))
        if not candidates:raise ValueError('a nonlinear target fragment is required')
        area=lambda t:np.linalg.norm(np.cross(x[t[1]]-x[t[0]],x[t[2]]-x[t[0]]))
        frame=max(candidates,key=area)
        if area(frame)<1.e-10:raise ValueError('a nonlinear target fragment is required')
        return cls((a,b),frame)

    def features(self,geometries):
        x=np.asarray(geometries);a,b=map(tuple,self.fragment_atoms)
        o,i,j=self.frame_atoms
        u=x[:,i]-x[:,o];u=u/np.sqrt(np.sum(u*u,axis=1))[:,None]
        v=x[:,j]-x[:,o];v=v-u*np.sum(u*v,axis=1)[:,None]
        v=v/np.sqrt(np.sum(v*v,axis=1))[:,None]
        basis=np.stack((u,v,np.cross(u,v)),axis=2)
        ca=x[:,a,:].mean(1);cb=x[:,b,:].mean(1)
        translation=np.einsum('ni,nij->nj',cb-ca,basis)
        relative=x[:,b,:]-cb[:,None,:]
        norm=np.sqrt(np.sum(relative*relative,axis=(1,2)))
        if len(b)>1:relative=relative/norm[:,None,None]
        shape=np.einsum('nai,nij->naj',relative,basis)
        return np.column_stack((translation,shape.reshape(len(x),-1)))

    def jets(self,geometries):
        x=np.asarray(geometries,float);value=self.features(x)
        jacobian=np.empty((len(x),x.shape[1]*3,value.shape[1]))
        for i in range(x.shape[1]*3):
            displaced=x.astype(complex);displaced.reshape(len(x),-1)[:,i]+=1.e-25j
            jacobian[:,i]=self.features(displaced).imag/1.e-25*BOHR_ANGSTROM
        return value,jacobian

    def symmetry_matrices(self,reference,pair_permutations):
        """Exact target orthogonal operations and partner atom permutations.

        A planar target admits both normal signs. They are included explicitly
        so parity and reflection are exact properties of the scalar kernel.
        """
        x=np.asarray(reference,float);a,b=map(tuple,self.fragment_atoms)
        o,i,j=self.frame_atoms;u=x[i]-x[o];u/=np.linalg.norm(u)
        v=x[j]-x[o];v-=u*(u@v);v/=np.linalg.norm(v)
        basis=np.stack((u,v,np.cross(u,v)),axis=1)
        local=(x[list(a)]-x[list(a)].mean(0))@basis
        na,nb=len(a),len(b);dimension=3*(1+nb);result=[]
        for p in pair_permutations:
            pa=[p[i*nb]//nb for i in range(na)];pb=[p[j]%nb for j in range(nb)]
            if tuple(pa[i]*nb+pb[j] for i in range(na) for j in range(nb))!=tuple(p):
                raise ValueError('fragment-preserving pair symmetry required')
            left,singular,right=np.linalg.svd(local.T@local[pa])
            signs=(1.,-1.) if singular[-1]<max(singular[0]*1.e-12,1.e-15) else (1.,)
            for sign in signs:
                operation=(left@np.diag([1.,1.,sign])@right).T
                # The action on a relative pose is the inverse target operation.
                if not np.allclose(local@operation.T,local[pa],atol=1.e-8,rtol=0):
                    raise ValueError('declared fragment symmetry is not geometrically exact')
                matrix=np.zeros((dimension,dimension));matrix[:3,:3]=operation
                for j,k in enumerate(pb):matrix[3+3*k:6+3*k,3+3*j:6+3*j]=operation
                if not any(np.allclose(matrix,m,atol=1.e-12,rtol=0) for m in result):
                    result.append(matrix)
        return tuple(result)


@dataclass(frozen=True)
class FragmentAngularGramChart:
    """One radial coordinate and bounded angular invariants for any two rotors.

    Centered fragment vectors have unit total squared norm. Their projections
    on the separation vector and mutual dot products describe orientation.
    The radial coordinate is the inverse fourth power of the RMS distance
    over all intermolecular atom pairs, determined entirely from geometry.
    """
    fragment_atoms: tuple

    def features(self,geometries):
        x=np.asarray(geometries);groups=tuple(tuple(g) for g in self.fragment_atoms)
        if (len(groups)!=2 or any(not g for g in groups)
                or sorted(sum(groups,()))!=list(range(x.shape[1]))):
            raise ValueError('two complete disjoint molecular atom sets required')
        centers=[x[:,g,:].mean(1) for g in groups]
        delta=centers[1]-centers[0];vectors=[];softening=np.zeros(len(x),dtype=x.dtype)
        for g,center in zip(groups,centers):
            v=x[:,g,:]-center[:,None,:]
            squared=np.sum(v*v,axis=(1,2));softening+=squared/len(g)
            if len(g)>1:v=v/np.sqrt(squared)[:,None,None]
            vectors.append(v)
        radius=np.sqrt(np.sum(delta*delta,axis=1)+softening)
        direction=delta/radius[:,None]
        a,b=vectors
        return np.column_stack((radius**-4,np.einsum('ni,nai->na',direction,a),
            np.einsum('ni,nbi->nb',direction,b),np.einsum('nai,nbi->nab',a,b).reshape(len(x),-1)))

    def jets(self,geometries):
        x=np.asarray(geometries,float);value=self.features(x)
        jacobian=np.empty((len(x),x.shape[1]*3,value.shape[1]))
        for i in range(x.shape[1]*3):
            displaced=x.astype(complex);displaced.reshape(len(x),-1)[:,i]+=1.e-25j
            jacobian[:,i]=self.features(displaced).imag/1.e-25*BOHR_ANGSTROM
        return value,jacobian

    def feature_permutations(self,pair_permutations):
        na,nb=map(len,self.fragment_atoms);result=[]
        for p in pair_permutations:
            a=[p[i*nb]//nb for i in range(na)];b=[p[j]%nb for j in range(nb)]
            if tuple(a[i]*nb+b[j] for i in range(na) for j in range(nb))!=tuple(p):
                raise ValueError('pair permutation must preserve the two-fragment product')
            result.append(tuple([0]+[1+i for i in a]+[1+na+j for j in b]
                +[1+na+nb+k for k in p]))
        return tuple(sorted(set(result)))


@dataclass
class PairDipoleMean:
    """Published-form 12-6 pair mean and dipole angular mean, fitted to QM jets.

    This is an interpolation mean, not a separately qualified molecular FF.
    Its coefficients are fitted directly to the declared QM training records.
    """
    pairs: tuple
    groups: tuple
    chart: RigidPoseChart
    coefficients: np.ndarray
    scale_angstrom: float = 3.

    def basis(self,geometries):
        x=np.asarray(geometries);pairs=np.asarray(self.pairs,int)
        rr=np.sqrt(np.sum((x[:,pairs[:,0]]-x[:,pairs[:,1]])**2,axis=2))
        count=max(self.groups)+1;blocks=[]
        for power in (6,12):
            values=(self.scale_angstrom/rr)**power
            blocks.extend([values[:,np.asarray(self.groups)==group].sum(1) for group in range(count)])
        q=self.chart.features(x);position=q[:,:3]
        radius=np.sqrt(np.sum(position*position,axis=1));unit=position/radius[:,None]
        direction=q[:,3:];dot=np.sum(direction*unit,axis=1)
        blocks.extend([(self.scale_angstrom/radius)**3*(direction[:,i]-3*unit[:,i]*dot) for i in (0,1)])
        return np.stack(blocks,axis=1)

    def basis_jets(self,geometries):
        x=np.asarray(geometries,float);value=self.basis(x)
        jac=np.empty((len(x),x.shape[1]*3,value.shape[1]))
        for i in range(x.shape[1]*3):
            shifted=x.astype(complex);shifted.reshape(len(x),-1)[:,i]+=1.e-25j
            jac[:,i]=self.basis(shifted).imag/1.e-25*BOHR_ANGSTROM
        return value,jac

    @classmethod
    def fit(cls,geometries,frames,observations,*,pairs,groups,chart,regularization=1e-8):
        from scipy.optimize import lsq_linear
        count=max(groups)+1
        model=cls(tuple(tuple(p) for p in pairs),tuple(groups),chart,np.zeros(2*count+2))
        value,jac=model.basis_jets(geometries)
        direction=np.einsum('nka,nap->nkp',np.asarray(frames),jac)
        design=np.concatenate((value[:,None],direction),axis=1).reshape(-1,value.shape[1])
        target=np.asarray(observations,float).ravel()
        scale=np.maximum(np.linalg.norm(design,axis=0),1e-12)
        matrix=design/scale
        matrix=np.vstack((matrix,np.sqrt(regularization)*np.eye(len(scale))))
        target=np.r_[target,np.zeros(len(scale))]
        lower=np.r_[np.full(count,-np.inf),np.zeros(count),[-np.inf,-np.inf]]
        upper=np.r_[np.zeros(count),np.full(count,np.inf),[np.inf,np.inf]]
        solution=lsq_linear(matrix,target,bounds=(lower,upper),tol=1e-12,max_iter=500)
        if not solution.success:raise ValueError('constrained pair mean did not converge')
        model.coefficients=solution.x/scale
        return model

    def predict_jets(self,geometries,frames):
        value,jac=self.basis_jets(geometries)
        e=value@self.coefficients
        gradient=np.einsum('nka,nap,p->nk',np.asarray(frames),jac,self.coefficients)
        return np.column_stack((e,gradient))

    def __call__(self,geometries):return self.basis(geometries)@self.coefficients

    def cartesian_energy_gradient(self,xyz):
        value,jac=self.basis_jets(np.asarray(xyz)[None])
        return float(value[0]@self.coefficients),(jac[0]@self.coefficients).reshape(np.asarray(xyz).shape)


class RigidNuclearChart(RigidPoseChart):
    """Both partner nuclei in the common body frame, retaining metric coupling."""

    def features(self, geometries):
        pose = super().features(geometries)
        x = np.asarray(geometries)
        bond = x[:, self.partner_atoms[1]]-x[:, self.partner_atoms[0]]
        length = np.sqrt(np.sum(bond*bond, axis=1))
        return np.column_stack((pose[:, :3], pose[:, :3]+length[:, None]*pose[:, 3:]))


@dataclass
class EnvelopedHermiteResidual:
    """Conservative, reflection-symmetrized Gaussian/Matern overlap residual.

    This is fitted to genuine QM residual jets. Its decaying envelope and all
    first derivatives enter the same covariance, rather than damping a fitted
    force independently. No electronic or force-field backend is imported.
    """
    points: np.ndarray
    directions: np.ndarray
    coefficients: np.ndarray
    lengths: np.ndarray
    mixture: float
    envelope_normalization: float
    envelope_scale_angstrom: float = 3.
    envelope_power: int = 4
    covariance_scale: float = .0025
    reflection: tuple = (1., 1., -1., 1., 1., -1.)
    matern_kind: str = 'matern52'
    envelope_indices: tuple = (0, 1, 2)
    symmetry_permutations: tuple = ()
    envelope_feature_power: int = 1
    symmetry_matrices: tuple = ()
    interaction_order: int = 0

    def __post_init__(self):
        for key in ('points', 'directions', 'coefficients', 'lengths'):
            setattr(self, key, np.asarray(getattr(self, key), float).copy())
        if self.points.ndim != 2:
            raise ValueError('finite compatible conservative residual parameters required')
        n, dimension = self.points.shape
        if (not dimension or not n or self.directions.ndim != 3
                or self.directions.shape[0] != n or self.directions.shape[2] != dimension
                or self.coefficients.shape != (n*(1+self.directions.shape[1]),)
                or self.lengths.shape != (dimension,) or np.any(self.lengths <= 0)
                or not all(np.all(np.isfinite(getattr(self, k))) for k in ('points', 'directions', 'coefficients', 'lengths'))
                or not 0 <= self.mixture <= 1 or self.matern_kind not in ('matern52', 'matern32')
                or min(self.envelope_normalization, self.envelope_scale_angstrom, self.covariance_scale) <= 0
                or not np.all(np.isfinite([self.mixture, self.envelope_normalization, self.envelope_scale_angstrom, self.covariance_scale]))
                or self.envelope_feature_power not in (-4, -1, 1)
                or int(self.envelope_power) != self.envelope_power or self.envelope_power <= 0
                or np.shape(self.reflection) != (dimension,) or not np.all(np.isin(self.reflection, (-1., 1.)))):
            raise ValueError('finite compatible conservative residual parameters required')
        indices = tuple(self.envelope_indices)
        if (not indices or len(set(indices)) != len(indices)
                or any(not isinstance(i, (int, np.integer)) or not 0 <= i < dimension for i in indices)):
            raise ValueError('valid distance-envelope indices required')
        permutations = tuple(tuple(p) for p in self.symmetry_permutations)
        identity = tuple(range(dimension))
        if permutations:
            if (identity not in permutations or len(set(permutations)) != len(permutations)
                    or any(sorted(p) != list(identity) for p in permutations)):
                raise ValueError('complete feature permutation group required')
            group = set(permutations)
            if any(tuple(p[i] for i in q) not in group for p in permutations for q in permutations):
                raise ValueError('closed feature permutation group required')
            for permutation in permutations:
                if (not np.array_equal(self.lengths, self.lengths[list(permutation)])
                        or set(permutation[i] for i in indices) != set(indices)):
                    raise ValueError('kernel metric and envelope must preserve feature symmetry')
        self.envelope_indices = indices
        self.symmetry_permutations = permutations
        matrices=tuple(np.array(m,float,copy=True) for m in self.symmetry_matrices)
        if matrices:
            identity=np.eye(dimension);metric=np.diag(1/self.lengths**2)
            projector=np.diag(np.isin(np.arange(dimension),indices).astype(float))
            close=lambda a,b:np.allclose(a,b,atol=1.e-10,rtol=1.e-10)
            if (permutations or not any(close(m,identity) for m in matrices)
                    or any(m.shape!=(dimension,dimension) or not np.isfinite(m).all() for m in matrices)
                    or any(not close(m@m.T,identity) or not close(m@metric@m.T,metric)
                           or not close(m@projector@m.T,projector) for m in matrices)
                    or any(not any(close(a@b,c) for c in matrices) for a in matrices for b in matrices)
                    or self.envelope_feature_power!=1):
                raise ValueError('closed orthogonal symmetries preserving metric and radial envelope required')
        self.symmetry_matrices=matrices
        if (type(self.interaction_order) is not int or not 0<=self.interaction_order<=dimension
                or (self.interaction_order and (matrices or self.mixture!=0))):
            raise ValueError('additive kernels require a permutation metric and zero Matern mixture')

    def envelope_operator(self, points, directions):
        x, dx = np.asarray(points, float), np.asarray(directions, float)
        indices = list(self.envelope_indices)
        z = x[:, indices]
        if self.envelope_feature_power < 0 and np.any(z <= 0):
            raise ValueError('positive inverse distances required for the decaying envelope')
        exponent=2/self.envelope_feature_power
        squares=z**exponent;radial_derivative=exponent*z**(exponent-1)
        if not np.isfinite(squares).all():
            raise ValueError('finite physical envelope radii required')
        r2 = np.sum(squares, axis=1)
        scale2 = self.envelope_scale_angstrom**2
        a = (1+r2/scale2)**(-self.envelope_power)/self.envelope_normalization
        da = (-self.envelope_power*a/(scale2+r2))[:, None]*np.einsum(
            'ni,nki->nk', radial_derivative, dx[:, :, indices])
        k = dx.shape[1]+1
        operator = np.zeros((len(x), k, k))
        operator[:, np.arange(k), np.arange(k)] = a[:, None]
        operator[:, 1:, 0] = da
        return operator

    def covariance(self, points, directions):
        x, dx = np.asarray(points, float), np.asarray(directions, float)
        left = self.envelope_operator(x, dx)
        right = self.envelope_operator(self.points, self.directions)
        n, m = len(x), len(self.points)
        kl, kr = dx.shape[1]+1, self.directions.shape[1]+1
        result = np.zeros((n, kl, m, kr))
        if self.symmetry_matrices:
            images=((self.points@m,self.directions@m) for m in self.symmetry_matrices)
        elif self.symmetry_permutations:
            images = ((self.points[:, p], self.directions[:, :, p])
                      for p in self.symmetry_permutations)
        else:
            images = ((self.points*signs, self.directions*signs)
                      for signs in (np.ones(x.shape[1]), np.asarray(self.reflection)))
        for y, dy in images:
            if self.interaction_order:
                from .additive_hermite import additive_covariance
                bare=additive_covariance(x,dx,y,dy,self.lengths,self.interaction_order)
            else:
                bare = (1-self.mixture)*_covariance(x, dx, y, dy, self.lengths, 'gaussian')
                bare += self.mixture*_covariance(x, dx, y, dy, self.lengths, self.matern_kind)
            result += np.einsum('nai,nimj,mbj->namb', left, bare.reshape(n, kl, m, kr), right)
        return self.covariance_scale*result.reshape(n*kl, m*kr)

    def predict(self, points, directions=None):
        x = np.asarray(points, float)
        dx = np.broadcast_to(np.eye(x.shape[1]), (len(x), x.shape[1], x.shape[1])) if directions is None else np.asarray(directions, float)
        value = (self.covariance(x, dx)@self.coefficients).reshape(len(x), 1+dx.shape[1])
        return value[:, 0], value[:, 1:]

    def energy_values(self, points):
        x = np.asarray(points, float)
        return self.predict(x, np.empty((len(x), 0, x.shape[1])))[0]

    def to_dict(self):
        record = dict(schema='matrix.bane.enveloped_hermite.v1', points=self.points.tolist(),
            directions=self.directions.tolist(), coefficients=self.coefficients.tolist(), lengths=self.lengths.tolist(),
            mixture=self.mixture, envelope_normalization=self.envelope_normalization,
            envelope_scale_angstrom=self.envelope_scale_angstrom, envelope_power=self.envelope_power,
            covariance_scale=self.covariance_scale, reflection=list(self.reflection), matern_kind=self.matern_kind)
        if self.envelope_indices != (0, 1, 2):
            record['envelope_indices'] = list(self.envelope_indices)
        if self.symmetry_permutations:
            record['symmetry_permutations'] = [list(p) for p in self.symmetry_permutations]
        if self.symmetry_matrices:
            record['symmetry_matrices']=[m.tolist() for m in self.symmetry_matrices]
        if self.interaction_order:
            record['interaction_order']=self.interaction_order
        if self.envelope_feature_power != 1:
            record['envelope_feature_power'] = self.envelope_feature_power
        return record

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.bane.enveloped_hermite.v1': raise ValueError('unsupported overlap residual')
        v = {k: record[k] for k in ('mixture', 'envelope_normalization', 'envelope_scale_angstrom',
                                   'envelope_power', 'covariance_scale', 'reflection')}
        v['matern_kind'] = record.get('matern_kind', 'matern52')
        v['envelope_indices'] = tuple(record.get('envelope_indices', (0, 1, 2)))
        v['symmetry_permutations'] = tuple(tuple(p) for p in record.get('symmetry_permutations', ()))
        v['symmetry_matrices'] = tuple(record.get('symmetry_matrices', ()))
        v['interaction_order'] = record.get('interaction_order',0)
        v['envelope_feature_power'] = record.get('envelope_feature_power', 1)
        v.update({k: np.asarray(record[k], float) for k in ('points', 'directions', 'coefficients', 'lengths')})
        return cls(**v)
