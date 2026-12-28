"""Correlated two-/three-mode DVR blocks for the full-metric product owner."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.sparse import csr_matrix,diags,eye,kron
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host
from matrix_trinity import ContractedQuadratureBlock,RovibPointField


class PermutedCoordinateField:
    def __init__(self,source,order):
        self.source=source;self.order=np.array(order,int);self.n=len(order)
        if sorted(order)!=list(range(self.n)):raise ValueError('coordinate order must be a permutation')
        self.coordinate_id=source.coordinate_id+':ordered:'+','.join(map(str,order))
    def __call__(self,q):
        original=np.empty_like(q);original[:,self.order]=q;f=self.source(original)
        indices=np.r_[self.order,np.arange(self.n,self.n+3)]
        return RovibPointField(f.metric_cm[:,indices][:,:,indices],f.log_density_gradient[:,self.order],
            f.potential_cm,f.dipole_debye,self.coordinate_id,f.provenance+'; coordinate permutation only')


def _sector_eigenvectors(h,mirror,levels,seed):
    n=h.shape[0];values=[];vectors=[];characters=[]
    for character in (1,-1):
        rr=[];cc=[];data=[];column=0
        for i,j in enumerate(mirror):
            if i>j:continue
            if i==j:
                if character==1:rr.append(i);cc.append(column);data.append(1.);column+=1
                continue
            rr.extend((i,int(j)));cc.extend((column,column));data.extend((1/np.sqrt(2),character/np.sqrt(2)));column+=1
        if not column:continue
        transform=csr_matrix((data,(rr,cc)),shape=(n,column));sector=transform.T@h@transform
        count=min(levels,column)
        if count>=column-1:
            e,u=eigh(sector.toarray(),subset_by_index=(0,count-1))
        else:
            e,u=eigsh(sector,k=count,which='SA',tol=1e-12,maxiter=20000,
                v0=np.random.default_rng(seed+(character==1)).normal(size=column))
            order=np.argsort(e);e=e[order];u=u[:,order]
        values.extend(e);vectors.extend((transform@u).T);characters.extend([character]*len(e))
    order=np.argsort(values)[:levels]
    return np.array(values)[order],np.array(vectors)[order].T,np.array(characters)[order]


def contracted_blocks(axes,sizes,field,levels,characters,*,cache_directory=None,source_signature=''):
    require_compute_host();n=sum(sizes);blocks=[];cuts=[];energies=[];details=[];offset=0
    f0=field(np.zeros((1,n)));owner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if cache_directory is not None:Path(cache_directory).mkdir(parents=True,exist_ok=True)
    for number,dimension in enumerate(sizes):
        current=axes[offset:offset+dimension];shape=tuple(len(a[0]) for a in current)
        identity=dict(source=source_signature,owner=owner,number=number,offset=offset,
            dimension=dimension,levels=levels,axes=[a[0].tolist() for a in current],characters=list(map(int,characters[offset:offset+dimension])))
        digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        path=None if cache_directory is None else Path(cache_directory)/f'block_{number}_{digest[:12]}.npz'
        if path is not None and path.exists():
            saved=np.load(path);block=ContractedQuadratureBlock(saved['coordinates'],saved['values'],saved['derivatives'])
            cut={key:saved[key] for key in ('metric','ell','potential','local_h','characters','energies')}
            meta=json.loads(path.with_suffix('.json').read_text());print('RESUME BLOCK',number,dimension,flush=True)
        else:
            indices=np.column_stack(np.unravel_index(np.arange(np.prod(shape)),shape))
            coordinates=np.column_stack([a[0][indices[:,i]] for i,a in enumerate(current)])
            q=np.zeros((len(coordinates),n));q[:,offset:offset+dimension]=coordinates;f=field(q)
            g=f.metric_cm[:,offset:offset+dimension,offset:offset+dimension]
            ell=f.log_density_gradient[:,offset:offset+dimension];v=f.potential_cm
            inside=np.flatnonzero(np.all((indices>0)&(indices<np.array(shape)-1),axis=1))
            injection=eye(len(indices),format='csr')[:,inside];derivatives=[];momenta=[]
            for i,a in enumerate(current):
                left=int(np.prod(shape[:i]));right=int(np.prod(shape[i+1:]))
                derivative=kron(eye(left,format='csr'),kron(csr_matrix(a[2]),eye(right,format='csr'),format='csr'),format='csr')
                derivatives.append(derivative)
                momenta.append(derivative[:,inside]-.5*diags(ell[:,i])@injection)
            h=diags(v[inside],format='csr')
            for i in range(dimension):
                for j in range(dimension):h=h+.5*momenta[i].T@(diags(g[:,i,j])@momenta[j])
            h=.5*(h+h.T);h=h.tocsr()
            reflected=indices.copy()
            for i,character in enumerate(characters[offset:offset+dimension]):
                if character==-1:reflected[:,i]=shape[i]-1-reflected[:,i]
            flat=np.ravel_multi_index(reflected.T,shape);inverse=np.full(len(indices),-1,int);inverse[inside]=np.arange(len(inside))
            mirror=inverse[flat[inside]]
            difference=h[mirror][:,mirror]-h
            symmetry_error=float(np.max(abs(difference.data),initial=0))
            if symmetry_error>1e-7:raise ValueError(('block reflection covariance failed',number,symmetry_error))
            h=.5*(h+h[mirror][:,mirror])
            print('SOLVE BLOCK',number,'coordinates',dimension,'DVR dimension',len(inside),'nnz',h.nnz,flush=True)
            e,u,character=_sector_eigenvectors(h,mirror,levels,397+number)
            phases=np.sign(u[np.argmax(abs(u),axis=0),np.arange(len(e))]);u*=phases
            full=injection@u;du=np.stack([operator@full for operator in derivatives],axis=1)
            block=ContractedQuadratureBlock(coordinates,full,du)
            local_h=u.T@(h@u);residual=float(np.max(np.linalg.norm(h@u-u*e[None,:],axis=0)))
            if residual>1e-6 or character[0]!=1:raise ValueError(('block eigensystem qualification failed',number,residual,character[0]))
            cut=dict(metric=g,ell=ell,potential=v,local_h=local_h,characters=character,energies=e)
            meta=dict(identity=identity,dimension=len(inside),nnz=h.nnz,maximum_eigen_residual_cm=residual,
                symmetry_residual_cm=symmetry_error,minimum_grid_potential_cm=float(v.min()),energies_cm=e.tolist(),characters=character.tolist())
            if path is not None:
                np.savez_compressed(path,coordinates=block.coordinates,values=block.values,derivatives=block.derivatives,**cut)
                path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
        blocks.append(block);cuts.append(cut);energies.append(cut['energies']);details.append(meta);offset+=dimension
    offsets=np.r_[0,np.cumsum(sizes)]
    def reference(q):
        g=np.zeros((len(q),n+3,n+3));g[:,n:,n:]=f0.metric_cm[0,n:,n:]
        ell=np.empty_like(q);v=np.zeros(len(q))
        for b,dimension in enumerate(sizes):
            node=[]
            for mode in range(offsets[b],offsets[b+1]):
                x=axes[mode][0];index=np.searchsorted(x,q[:,mode]);index=np.clip(index,0,len(x)-1)
                if np.max(abs(x[index]-q[:,mode]))>1e-11:raise ValueError('block reference evaluated off its fixed rule')
                node.append(index)
            ids=np.ravel_multi_index(tuple(node),tuple(len(a[0]) for a in axes[offsets[b]:offsets[b+1]]))
            g[:,offsets[b]:offsets[b+1],offsets[b]:offsets[b+1]]=cuts[b]['metric'][ids]
            ell[:,offsets[b]:offsets[b+1]]=cuts[b]['ell'][ids];v+=cuts[b]['potential'][ids]
        v-=(len(sizes)-1)*f0.potential_cm[0]
        return RovibPointField(g,ell,v,np.zeros((len(q),3)),f0.coordinate_id,'exact correlated-block cut reference')
    def reference_matrix(rows):
        h=-(len(sizes)-1)*f0.potential_cm[0]*np.eye(len(rows))
        for b,cut in enumerate(cuts):
            mask=np.ones(h.shape,bool)
            for j in range(len(sizes)):
                if j!=b:mask&=rows[:,None,j]==rows[None,:,j]
            h+=cut['local_h'][np.ix_(rows[:,b],rows[:,b])]*mask
        return h
    return tuple(blocks),reference,reference_matrix,tuple(energies),details
