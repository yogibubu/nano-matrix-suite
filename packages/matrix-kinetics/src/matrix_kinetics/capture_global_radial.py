"""Global radial/angular Gaussian energy--gradient capture residual.

Uses native invariant jets and residual covariance, with no local Hessians.
Physical coefficients and the residual are solved in one convex problem.
Only construction observations are accepted by the coefficient solver.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import nnls
from matrix_architect.partitioned_residual import ResidualJets,residual_covariance
from .capture_local_orientation import gram_orientation_points


def radial_angular_jets(points,directions,radial_extent,projection_stop):
    q=np.asarray(points,float);dq=np.asarray(directions,float)
    z,dz=gram_orientation_points(q,dq,np.ones(q.shape[1]),projection_stop,radial_extent)
    r2=q[:,0]**-.5-radial_extent
    if np.any(r2<=0):raise ValueError('distinct fragment centroids required')
    r=np.sqrt(r2);z[:,0]=r
    dz[:,:,0]=-dq[:,:,0]*q[:,0,None]**-1.5/(4*r[:,None])
    return z,dz


def short_range_jets(z,dz,maximum_radius,transition):
    if maximum_radius<=0 or transition<=0:raise ValueError('positive fixed radial window required')
    r=z[:,0];t=(r-maximum_radius)/transition
    w=np.ones(len(r));dw=np.zeros(len(r))
    middle=(t>0)&(t<1);u=t[middle]
    w[middle]=1-10*u**3+15*u**4-6*u**5
    dw[middle]=(-30*u**2+60*u**3-30*u**4)/transition
    w[t>=1]=0
    return ResidualJets(z,dz,w[:,None],dw[:,None,None]*dz[:,:,:1])


@dataclass
class GlobalRadialAngularResidual:
    training: ResidualJets
    coefficients: np.ndarray
    lengths: np.ndarray
    permutations: tuple
    radial_extent: float
    projection_stop: int
    maximum_radius: float
    transition: float
    envelope_feature_power: int=-4

    def __post_init__(self):
        self.coefficients=np.array(self.coefficients,float)
        self.lengths=np.array(self.lengths,float)
        self.permutations=tuple(tuple(p) for p in self.permutations)
        if (self.coefficients.shape!=(len(self.training.descriptors)*(1+self.training.derivatives.shape[1]),)
            or not np.isfinite(self.coefficients).all() or self.lengths.shape!=(self.training.descriptors.shape[1],)
            or np.any(self.lengths<=0) or not np.isfinite(self.lengths).all()):
            raise ValueError('compatible finite global kernel coefficients and metric required')

    def query_jets(self,q,dq):
        z,dz=radial_angular_jets(q,dq,self.radial_extent,self.projection_stop)
        return short_range_jets(z,dz,self.maximum_radius,self.transition)

    def predict(self,points,directions=None):
        q=np.asarray(points,float);d=q.shape[1]
        dq=np.broadcast_to(np.eye(d),(len(q),d,d)) if directions is None else np.asarray(directions,float)
        pieces=[]
        for start in range(0,len(q),32):
            jets=self.query_jets(q[start:start+32],dq[start:start+32])
            matrix=residual_covariance(jets,self.training,length=self.lengths,permutations=self.permutations)
            pieces.append((matrix@self.coefficients).reshape(len(jets.descriptors),1+dq.shape[1]))
        result=np.concatenate(pieces) if pieces else np.empty((0,1+dq.shape[1]))
        return result[:,0],result[:,1:]

    def energy_values(self,points):
        q=np.asarray(points,float);return self.predict(q,np.empty((len(q),0,q.shape[1])))[0]

    def to_dict(self):
        return dict(schema='matrix.bane.global_radial_angular_residual.v1',
            training={k:getattr(self.training,k).tolist() for k in ('descriptors','derivatives','amplitudes','amplitude_derivatives')},
            coefficients=self.coefficients.tolist(),lengths=self.lengths.tolist(),permutations=self.permutations,
            radial_extent=self.radial_extent,projection_stop=self.projection_stop,
            maximum_radius=self.maximum_radius,transition=self.transition)

    @classmethod
    def from_dict(cls,r):
        if r.get('schema')!='matrix.bane.global_radial_angular_residual.v1':raise ValueError('unsupported global capture residual')
        return cls(ResidualJets(**r['training']),**{k:v for k,v in r.items() if k not in ('schema','training')})


class GlobalKernelFactor:
    """One fixed metric/ridge factor, reusable across repulsive exponents."""
    def __init__(self,jets,*,lengths,permutations,ridge,kernel=None,saved_factor=None):
        if not np.isfinite(ridge) or ridge<=0:raise ValueError('positive ridge required')
        self.jets=jets;self.lengths=np.array(lengths);self.permutations=tuple(map(tuple,permutations));self.ridge=ridge
        self.kernel=(residual_covariance(jets,jets,length=self.lengths,permutations=self.permutations)
                     if kernel is None else np.asarray(kernel,float))
        self.kernel=.5*(self.kernel+self.kernel.T)
        self.weights=np.full(len(self.kernel),1e4)
        self.scale=float(np.mean(np.diag(self.kernel)*self.weights**2))
        if not self.scale>0:raise ValueError('nonzero finite covariance scale required')
        self.system=self.kernel*self.weights[:,None]*self.weights[None,:]/self.scale
        self.system.flat[::len(self.system)+1]+=ridge
        self.factor=cho_factor(self.system,lower=True,check_finite=True) if saved_factor is None else (np.asarray(saved_factor,float),True)
        if self.factor[0].shape!=self.system.shape or not np.isfinite(self.factor[0]).all():
            raise ValueError("matching finite kernel factor required")

    def fit(self,design,target,*,source_roles,physical_ridge=1e-8):
        if not np.isfinite(physical_ridge) or physical_ridge<=0:raise ValueError("positive physical ridge required")
        n=len(self.jets.descriptors);m=1+self.jets.derivatives.shape[1]
        a=np.asarray(design,float);y=np.asarray(target,float)
        if (a.ndim!=3 or a.shape[:2]!=(n,m) or y.shape!=(n,m)
            or len(source_roles)!=n or any(r!='qm_training' for r in source_roles)
            or not np.isfinite(a).all() or not np.isfinite(y).all()):
            raise ValueError('finite construction E/G and physical design only required')
        p=a.shape[-1];t=a.reshape(-1,p)*self.weights[:,None];b=y.ravel()*self.weights
        scales=np.linalg.norm(t,axis=0)
        if np.any(scales==0):raise ValueError('unobserved physical parameter column')
        floor=np.zeros(p);floor[::4]=1e-12
        lower=np.tril(self.factor[0]);root=np.sqrt(self.ridge)
        matrix=np.vstack((root*solve_triangular(lower,t/scales,lower=True),np.sqrt(physical_ridge)*np.eye(p)))
        rhs=np.r_[root*solve_triangular(lower,b-t@floor,lower=True),np.zeros(p)]
        z,cost=nnls(matrix,rhs,maxiter=50*p)
        physical=floor+z/scales
        alpha=cho_solve(self.factor,b-t@physical)
        coefficients=self.weights*alpha/self.scale
        gradient=matrix.T@(matrix@z-rhs);step=max(1.,np.linalg.norm(matrix.T@matrix,ord=np.inf))
        kkt=float(np.linalg.norm(z-np.maximum(0,z-gradient/step),ord=np.inf)/max(1.,np.linalg.norm(z,ord=np.inf)))
        equation=self.system@alpha-(b-t@physical)
        denom=np.linalg.norm(self.system,ord=np.inf)*np.linalg.norm(alpha,ord=np.inf)+np.linalg.norm(b-t@physical,ord=np.inf)
        backward=float(np.linalg.norm(equation,ord=np.inf)/denom) if denom else 0.
        prediction=(a@physical)+(self.kernel@coefficients).reshape(n,m)
        error=abs(prediction-y)
        return physical,coefficients,dict(relative_projected_kkt=kkt,relative_backward_error=backward,
            numerically_converged=bool(kkt<=1e-8 and backward<=1e-12),objective=float(cost**2),
            training_energy_max=float(error[:,0].max()),training_gradient_max=float(error[:,1:].max()),
            training_pass=bool(error.max()<=1e-4),coefficient_scales=scales.tolist(),covariance_scale=self.scale,
            row_count=n*m,physical_parameter_count=p,maxiter=50*p)


def grouped_training_folds(descriptors,permutations,ids,radial_groups,fold_count=5):
    """Deterministic geometry-only folds: symmetry orbits and whole radial rays."""
    import hashlib,json
    z=np.asarray(descriptors,float);ids=list(map(str,ids));n=len(z);parent=list(range(n))
    if n!=len(ids) or fold_count<2:raise ValueError('matching training IDs and finite fold count required')
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for p in permutations:
        equal=(abs(z[:,None,0]-z[None,:,0])<=1e-10)&(abs(z[:,None,1:]-z[None,:,list(p)[1:]]).max(2)<=1e-10)
        for i,j in zip(*np.where(np.triu(equal,1))):union(int(i),int(j))
    for group in radial_groups:
        group=list(group)
        for j in group[1:]:union(group[0],j)
    groups={}
    for i in range(n):groups.setdefault(find(i),[]).append(i)
    if len(groups)<fold_count:raise ValueError('insufficient independent geometric groups for fixed folds')
    def key(g):
        digest=hashlib.sha256(json.dumps(sorted(ids[i] for i in g),separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        return -len(g),digest
    ordered=sorted(groups.values(),key=key);sizes=np.zeros(fold_count,int);fold=np.empty(n,int)
    for group in ordered:
        k=int(np.argmin(sizes));fold[group]=k;sizes[k]+=len(group)
    if np.any(sizes==0):raise ValueError('empty fixed validation fold')
    return fold,tuple(tuple(g) for g in ordered)
