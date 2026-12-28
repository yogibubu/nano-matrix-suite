"""Five-coordinate kinetic increment through G'', in the frozen FAM frame.

Subtract the three-LAM Taylor metric already represented by the DVR reference.
The scalar through the same physical perturbation order is its reference value;
it shifts all levels equally and therefore cancels from transition frequencies.
No third or higher derivative of G is acquired or inferred.
"""
import itertools
import json
import numpy as np

ACTIVE=(0,2,3,10,11)
SCALE=2*505379.0090099937/29979.2458


def prepare_metric(campaign, destination, active=ACTIVE, *, subtract_reference=True,
                   metric_points=None):
    active=tuple(active);n=len(active)
    if active[:3]!=(0,2,3) or len(set(active))!=n:raise ValueError("Three LAM must precede the distinct SAM coordinates")
    from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
    cfg=np.load(campaign/'DVR_NH2/chart.npz')
    ref=cfg['reference_A'];m=cfg['masses_amu'];S=cfg['sonic_displacement_per_q']
    definition=read_gic_definition_from_xyzin(campaign/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definition,ref,m,tolerance=1e-12,max_iterations=80)
    cache={}
    def metric(q,axes):
        key=(tuple(q),tuple(axes))
        if key in cache:return cache[key]
        full=np.zeros(12);full[list(axes)]=q
        x=chart.geometry_at_displacement_angstrom(S@full)
        B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows)
        d=np.linalg.solve(np.vstack([B,chart.rigid_constraint_rows]),np.vstack([S,np.zeros((6,12))])).reshape(6,3,12)
        x=x-np.average(x,axis=0,weights=m)
        rotations=np.cross(np.eye(3)[:,None,:],x[None,:,:]).transpose(1,2,0)
        tangent=np.concatenate([d[:,:,list(axes)],rotations],axis=2)
        cov=np.einsum('iap,i,iaq->pq',tangent,m,tangent)
        value=SCALE*np.linalg.inv(cov)
        cache[key]=.5*(value+value.T)
        return cache[key]
    if metric_points is not None:
        points=np.asarray(metric_points,float)
        if points.ndim!=2 or points.shape[1]!=n or not np.all(np.isfinite(points)):
            raise ValueError('Finite points in the declared active curvilinear coordinates required')
        return np.stack([metric(q,active) for q in points])
    def difference(q):
        out=metric(q,active)[:n,:n].copy()
        if subtract_reference:
            out[:3,:3]-=metric(q[:3],active[:3])[:3,:3]
            out[3:,3:]-=np.diag(cfg['frequencies_cm'][list(active[3:])])
        return out
    zero=np.zeros(n);g0=difference(zero);jets=[]
    parity=np.array([-1,-1,-1]+[1]*(n-3))
    for h in (.02,.01):
        g1=np.zeros((n,n,n));g2=np.zeros((n,n,n,n));eye=h*np.eye(n)
        for k in range(n):
            plus=difference(eye[k]);minus=difference(-eye[k])
            g1[:,:,k]=(plus-minus)/(2*h)
            g2[:,:,k,k]=(plus+minus-2*g0)/h**2
            for l in range(k):
                value=(difference(eye[k]+eye[l])-difference(eye[k]-eye[l])-difference(-eye[k]+eye[l])+difference(-eye[k]-eye[l]))/(4*h*h)
                g2[:,:,k,l]=g2[:,:,l,k]=value
        # Reflection is an exact molecular symmetry, not numerical screening.
        g1*=((parity[:,None,None]*parity[None,:,None]*parity[None,None,:])==1)
        g2*=((parity[:,None,None,None]*parity[None,:,None,None]*parity[None,None,:,None]*parity[None,None,None,:])==1)
        jets.append((g1,g2))
    g1=(4*jets[1][0]-jets[0][0])/3;g2=(4*jets[1][1]-jets[0][1])/3
    # J=0 flat-measure scalar at the reference uses only the same G' and G''.
    def scalar(axes,h):
        n=len(axes);q=np.zeros(n);eye=h*np.eye(n);g=metric(q,axes)
        log=lambda x:-.5*np.linalg.slogdet(metric(x,axes))[1]
        l0=log(q);dl=np.zeros(n);ddl=np.zeros((n,n));dg=np.zeros((n,n,n))
        for i in range(n):
            dl[i]=(log(eye[i])-log(-eye[i]))/(2*h)
            ddl[i,i]=(log(eye[i])+log(-eye[i])-2*l0)/h**2
            dg[i]=(metric(eye[i],axes)[:n,:n]-metric(-eye[i],axes)[:n,:n])/(2*h)
            for j in range(i):
                ddl[i,j]=ddl[j,i]=(log(eye[i]+eye[j])-log(eye[i]-eye[j])-log(-eye[i]+eye[j])+log(-eye[i]-eye[j]))/(4*h*h)
        return .25*(np.sum(g[:n,:n]*ddl)+np.einsum('iij->j',dg)@dl)+.125*dl@g[:n,:n]@dl
    sc=[scalar(active,h)-(scalar(active[:3],h) if subtract_reference else 0.) for h in (.02,.01)]
    scalar0=(4*sc[1]-sc[0])/3
    report=dict(active_modes_one_based=[x+1 for x in active],metric_order=2,
        construction=('active-coordinate plus rotation inverse mass metric minus three-LAM metric and harmonic SAM block'
                      if subtract_reference else 'complete active-coordinate plus rotation inverse mass metric'),
        reference_subtracted=subtract_reference,
        metric_evaluations=len(cache),steps_dimensionless=[.02,.01],
        max_G1_refinement_cm=float(np.max(abs(jets[1][0]-jets[0][0]))/3),
        max_G2_refinement_cm=float(np.max(abs(jets[1][1]-jets[0][1]))/3),
        scalar_reference_increment_cm=float(scalar0),scalar_refinement_cm=float(abs(sc[1]-sc[0])/3),
        scalar_scope='reference constant at quartic perturbative order; cancels from every transition',
        scope=f'three LAM plus {n-3} SAM; {12-n} vibrational coordinates frozen')
    np.savez_compressed(destination,g0=g0,g1=g1,g2=g2,
        g1_coarse=jets[0][0],g2_coarse=jets[0][1],g1_fine=jets[1][0],g2_fine=jets[1][1],scalar0=scalar0)
    destination.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


class WeakLAMProjection:
    """Flux-v3 weak moments, including the identical Dirichlet face completion.

    Never multiply contracted momentum and coordinate matrices: primitive
    derivative actions retain all intermediate states outside the contraction.
    """
    def __init__(self,vectors,coordinates):
        self.v=np.asarray(vectors).real;self.coordinates=coordinates
        self.shape=tuple(map(len,coordinates));self.n=self.v.shape[1]
        self.grid=np.stack([x.ravel() for x in np.meshgrid(*coordinates,indexing='ij')],axis=1)
        tensor=self.v.reshape(*self.shape,self.n);self.actions={};self.cache={}
        for orientation in (-1,1):
            for axis,c in enumerate(coordinates):
                spacing=c[1]-c[0];shift=np.zeros_like(tensor)
                cur=[slice(None)]*4;neighbor=cur.copy()
                if orientation<0:
                    cur[axis]=slice(1,None);neighbor[axis]=slice(None,-1)
                    shift[tuple(cur)]=tensor[tuple(neighbor)]
                    derivative=(tensor-shift)/spacing
                else:
                    cur[axis]=slice(None,-1);neighbor[axis]=slice(1,None)
                    shift[tuple(cur)]=tensor[tuple(neighbor)]
                    derivative=(shift-tensor)/spacing
                self.actions[orientation,axis]=-1j*derivative.reshape(-1,self.n)
    def project(self,left,right,powers):
        key=(left,right,tuple(powers))
        if key in self.cache:return self.cache[key]
        weight=np.prod(self.grid**np.asarray(powers)[None,:],axis=1)
        value=np.zeros((self.n,self.n),complex)
        for orientation in (-1,1):
            l=self.v if left is None else self.actions[orientation,left]
            r=self.v if right is None else self.actions[orientation,right]
            value+=.5*(l.conj().T@(weight[:,None]*r))
        if left is not None and left==right:
            axis=left;spacing=self.coordinates[axis][1]-self.coordinates[axis][0]
            for side in (0,-1):
                sl=[slice(None)]*3;sl[axis]=side;sl=tuple(sl)
                vv=self.v.reshape(*self.shape,self.n)[sl].reshape(-1,self.n)
                ww=weight.reshape(self.shape)[sl].ravel()
                value+=.5*(vv.conj().T@(ww[:,None]*vv))/spacing**2
        self.cache[key]=value
        return value


def kinetic_matrix(jets,projection,occupations,maximum,refinement='richardson'):
    """Contract 1/2 p_i (dG0+dG1*q+dG2*q*q/2) p_j."""
    n=len(occupations);count=projection.n;dim=maximum+5
    q=np.diag(np.sqrt(np.arange(1,dim)/2),1);q=q+q.T
    p=1j*(np.diag(np.sqrt(np.arange(1,dim)/2),-1)-np.diag(np.sqrt(np.arange(1,dim)/2),1))
    g1=jets['g1'] if refinement=='richardson' else jets['g1_'+refinement]
    g2=jets['g2'] if refinement=='richardson' else jets['g2_'+refinement]
    grouped={};bath_cache={}
    def add(i,j,indices,coefficient):
        if coefficient==0:return
        powers=tuple(indices.count(a) for a in range(3));left=i if i<3 else None;right=j if j<3 else None
        words=[]
        for axis in (3,4):
            words.append(('p' if i==axis else '')+'q'*indices.count(axis)+('p' if j==axis else ''))
        key=tuple(words)
        a=coefficient*projection.project(left,right,powers)
        if key in grouped:grouped[key]+=a
        else:grouped[key]=a
    for i,j in itertools.product(range(5),repeat=2):
        add(i,j,(),.5*jets['g0'][i,j])
        for k in range(5):
            add(i,j,(k,),.5*g1[i,j,k])
            for l in range(k,5):add(i,j,(k,l),g2[i,j,k,l]*(.25 if k==l else .5))
    value=np.zeros((count*n,count*n),complex)
    for words,a in grouped.items():
        b=np.ones((n,n),complex)
        for axis,word in enumerate(words):
            if word not in bath_cache:
                operator=np.eye(dim,dtype=complex)
                for token in word:operator=operator@({'q':q,'p':p}[token])
                bath_cache[word]=operator
            b*=bath_cache[word][occupations[:,axis,None],occupations[None,:,axis]]
        value+=np.kron(a,b)
    error=float(np.max(abs(value-value.conj().T)))
    if error>1e-7:raise RuntimeError(f'Mixed kinetic is not Hermitian: {error}')
    if np.max(abs(value.imag))>1e-7:raise RuntimeError('Real kinetic representation expected')
    return .5*(value.real+value.real.T),error
