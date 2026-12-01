"""Bounded modal/quadrature utilities for the nonpolynomial validation runs."""
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_jacobi, eval_legendre


def require_compute_host():
    host = platform.node().split('.')[0]
    if platform.system() == 'Darwin':
        if subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip() != 'Mac15,14':
            raise SystemExit('MAC-STUDIO or Oracle required; laptop calculation forbidden')
    elif host != 'oracle': raise SystemExit('MAC-STUDIO or Oracle required')
    return platform.node()


require_compute_host()
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted((REPO/'packages').glob('*/src'))]
from matrix_trinity import ContractedQuadratureBlock, RovibPointField, sample_contracted_product_indices


def lobatto(n, bounds):
    x = np.r_[-1.,roots_jacobi(n-2,1,1)[0],1.]; p=eval_legendre(n-1,x)
    scale=(bounds[1]-bounds[0])/2; w=2/(n*(n-1)*p*p)*scale
    delta=x[:,None]-x[None,:]; np.fill_diagonal(delta,1.)
    d=p[:,None]/p[None,:]/delta; np.fill_diagonal(d,0.)
    d[0,0]=-n*(n-1)/4;d[-1,-1]=n*(n-1)/4;d/=scale
    return (bounds[0]+bounds[1])/2+scale*x,w,np.sqrt(w[:,None]/w[None,:])*d


def product_configurations(dimensions, total_quanta):
    rows=[]
    def visit(prefix, remaining):
        k=len(prefix)
        if k==len(dimensions): rows.append(tuple(prefix));return
        for v in range(min(dimensions[k]-1,remaining)+1):visit(prefix+[v],remaining-v)
    visit([],total_quanta)
    return np.array(sorted(rows,key=lambda r:(sum(r),r)),dtype=np.int64)


def cut_modals(axes, center, field, levels, *, pair_reference=False):
    n=len(axes); center=np.asarray(center); f0=field(center[None]); g0=f0.metric_cm[0]
    blocks=[]; cuts=[]; momenta=[]; energies=[]
    for i,(x,w,d) in enumerate(axes):
        q=np.broadcast_to(center,(len(x),n)).copy();q[:,i]=x; f=field(q)
        p=-1j*(d-.5*np.diag(f.log_density_gradient[:,i]))
        h=.5*p.conj().T@(f.metric_cm[:,i,i,None]*p)+np.diag(f.potential_cm)
        e,u=eigh(h[1:-1,1:-1],subset_by_index=(0,levels-1))
        ufull=np.zeros((len(x),levels));ufull[1:-1]=np.real_if_close(u)
        blocks.append(ContractedQuadratureBlock(x[:,None],ufull,(d@ufull)[:,None,:]))
        momenta.append(ufull.T@p@ufull);energies.append(e)
        cuts.append((f.metric_cm[:,i,i],f.log_density_gradient[:,i],f.potential_cm))
    pairs=[]
    if pair_reference:
        for i in range(n):
            for j in range(i+1,n):
                ni,nj=len(axes[i][0]),len(axes[j][0])
                q=np.broadcast_to(center,(ni,nj,n)).copy()
                q[:,:,i]=axes[i][0][:,None];q[:,:,j]=axes[j][0][None,:]
                delta=field(q.reshape(-1,n)).potential_cm.reshape(ni,nj)-cuts[i][2][:,None]-cuts[j][2][None,:]+f0.potential_cm[0]
                b=np.kron(blocks[i].values,blocks[j].values)
                pair=b.T@(delta.reshape(-1,1)*b)
                pairs.append((i,j,delta,pair))
    def reference(points):
        g=np.broadcast_to(g0,(len(points),n+3,n+3)).copy(); g[:,:n,n:]=0;g[:,n:,:n]=0
        ell=np.empty_like(points);v=np.zeros(len(points))
        node_ids=[]
        for i,(x,_,_) in enumerate(axes):
            ids=np.searchsorted(x,points[:,i]);ids=np.clip(ids,0,len(x)-1)
            if not np.allclose(x[ids],points[:,i],atol=1e-12,rtol=0):raise ValueError('cut reference requested off its finite rule')
            node_ids.append(ids)
            g[:,i,i]=cuts[i][0][ids];ell[:,i]=cuts[i][1][ids];v+=cuts[i][2][ids]
        v-=(n-1)*f0.potential_cm[0]
        for i,j,delta,_ in pairs:v+=delta[node_ids[i],node_ids[j]]
        dip=None if f0.dipole_debye is None else np.broadcast_to(f0.dipole_debye,(len(points),3))
        return RovibPointField(g,ell,v,dip,f0.coordinate_id,'exact one-mode-cut plus equilibrium cross-kinetic reference')
    def reference_matrix(rows):
        h=np.diag(sum(energies[i][rows[:,i]] for i in range(n))-(n-1)*f0.potential_cm[0]).astype(complex)
        for i in range(n):
            for j in range(i+1,n):
                mask=np.ones(h.shape,bool)
                for k in range(n):
                    if k not in (i,j):mask&=rows[:,None,k]==rows[None,:,k]
                pi,pj=momenta[i],momenta[j];ii=rows[:,i];jj=rows[:,j]
                term=pi.conj().T[ii[:,None],ii[None,:]]*pj[jj[:,None],jj[None,:]]
                term+=pi[ii[:,None],ii[None,:]]*pj.conj().T[jj[:,None],jj[None,:]]
                h+=.5*g0[i,j]*term*mask
        for i,j,_,pair in pairs:
            mask=np.ones(h.shape,bool)
            for k in range(n):
                if k not in (i,j):mask&=rows[:,None,k]==rows[None,:,k]
            ids=rows[:,i]*levels+rows[:,j]
            h+=pair[ids[:,None],ids[None,:]]*mask
        return h
    return tuple(blocks),reference,reference_matrix


def sampled_product_rule(blocks, reference_rows, power, seed, *, uniform_fraction=.1):
    """Joint Sobol mixture with full derivative/boundary support.

    Uniform mass is essential: Dirichlet function values vanish on boundary
    nodes while their derivatives do not. Density-only sampling misses them.
    """
    return sample_contracted_product_indices(blocks,reference_rows,sample_power=power,seed=seed,
        uniform_fraction=uniform_fraction,maximum_workspace_bytes=4*1024**3)
