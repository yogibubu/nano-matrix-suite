"""Complete-space GGA response with reusable grid orbital values.

Uses native PySCF AO grids and LibXC derivatives; only the contraction order
changes. All occupied/virtual orbitals and quadrature points are retained.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil

import numpy as np


def _pack_gga_vectors(vectors,no,nv):
    batch=len(vectors);shaped=vectors.reshape(batch,no,nv)
    return (np.ascontiguousarray(shaped.transpose(1,0,2)).reshape(no,-1),
            np.ascontiguousarray(shaped.transpose(2,0,1)).reshape(nv,-1))


def _gga_work_arrays(work,ngrid,batch,no,nv,dtype):
    key=(ngrid,batch,no,nv,np.dtype(dtype).str)
    if work.get('key')!=key:
        work.clear();work['key']=key
        shapes=dict(base=(ngrid,batch,nv),dual=(ngrid,batch,no),
            rho=(4,batch,ngrid),weights=(4,batch,ngrid),temporary=(batch,ngrid),
            right=(ngrid,batch,nv),left=(ngrid,batch,no),
            value=(no,batch,nv),second=(batch,no,nv))
        work.update({name:np.empty(shape,dtype=dtype) for name,shape in shapes.items()})
    return work


def gga_mo_action(occupied,virtual,weighted_kernel,vectors,*,packed=None,work=None):
    """Complete singlet GGA projection, with optional internal reusable buffers.

    Jets have shape (4, grid, orbital); the kernel includes quadrature weights
    and native spin factors. A supplied work dictionary owns the returned
    scratch array, which must be consumed before its next use.
    """
    no,nv=occupied.shape[2],virtual.shape[2]
    batch=len(vectors);ngrid=occupied.shape[1]
    columns,dual_columns=_pack_gga_vectors(vectors,no,nv) if packed is None else packed
    w=_gga_work_arrays({} if work is None else work,ngrid,batch,no,nv,np.result_type(vectors,float))
    base,dual,rho,weights=w['base'],w['dual'],w['rho'],w['weights']
    np.matmul(occupied[0],columns,out=base.reshape(ngrid,-1))
    np.matmul(virtual[0],dual_columns,out=dual.reshape(ngrid,-1))
    np.einsum('gba,ga->bg',base,virtual[0],out=rho[0]);rho[0]*=2
    for k in range(1,4):
        np.einsum('gbi,gi->bg',dual,occupied[k],out=rho[k])
        np.einsum('gba,ga->bg',base,virtual[k],out=w['temporary'])
        rho[k]+=w['temporary'];rho[k]*=2
    np.einsum('xyg,ybg->xbg',weighted_kernel,rho,out=weights)
    np.einsum('xbg,xga->gba',weights,virtual,out=w['right'])
    np.matmul(occupied[0].T,w['right'].reshape(ngrid,-1),out=w['value'].reshape(no,-1))
    np.einsum('kbg,kgi->gbi',weights[1:],occupied[1:],out=w['left'])
    np.matmul(w['left'].reshape(ngrid,batch*no).T,virtual[0],out=w['second'].reshape(batch*no,nv))
    w['second']+=w['value'].transpose(1,0,2)
    return w['second'].reshape(batch,-1)


class GGAOrbitalGridResponse:
    """Bounded, resumable orbital-jet cache for native singlet GGA kernels."""

    def __init__(self,mean_field,directory,*,blocksize=2240):
        from pyscf import lib,__version__
        from threadpoolctl import ThreadpoolController
        from .df_tda import _atomic_json,_digest_array
        from .tda_operator import _reference_signature
        ni=mean_field._numint;mol=mean_field.mol;grids=mean_field.grids
        if ni._xc_type(mean_field.xc)!='GGA' or mean_field.do_nlc():
            raise ValueError('The complete MO-grid cache supports GGA without nonlocal correlation')
        if int(blocksize)!=blocksize or blocksize<1:
            raise ValueError('Positive grid block size required')
        # Use the same native spin-resolved functional derivative as singlet TDA.
        _,_,spin_kernel=ni.cache_xc_kernel(mol,grids,mean_field.xc,
                                          mean_field.mo_coeff,mean_field.mo_occ,spin=1)
        kernel=.5*(spin_kernel[0,:,0]+spin_kernel[0,:,1])
        if kernel.shape!=(4,4,len(grids.weights)) or not np.isfinite(kernel).all():
            raise ValueError('Invalid native spin-resolved GGA kernel')
        co=mean_field.mo_coeff[:,mean_field.mo_occ==2]
        cv=mean_field.mo_coeff[:,mean_field.mo_occ==0]
        if np.iscomplexobj(co) or np.iscomplexobj(cv):raise ValueError('Real orbitals required')
        self.no,self.nv=co.shape[1],cv.shape[1]
        self.n=self.no*self.nv
        identity=dict(schema='matrix.pyscf.gga_orbital_grid.v1',
            reference_signature=_reference_signature(mean_field),
            coordinates_sha256=_digest_array(grids.coords),weights_sha256=_digest_array(grids.weights),
            kernel_sha256=_digest_array(kernel),blocksize=int(blocksize),
            pyscf_version=__version__,ao_cutoff=float(grids.cutoff),
            density_cutoff=float(ni.cutoff))
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        self.directory=Path(directory)/key;self.directory.mkdir(parents=True,exist_ok=True)
        status=self.directory/'status.json'
        self.state=json.loads(status.read_text()) if status.exists() else None
        if self.state is not None and self.state['identity']!=identity:
            raise ValueError('The orbital grid belongs to another electronic reference')
        if self.state is None:
            required=len(grids.weights)*(4*(co.shape[1]+cv.shape[1])+16)*8
            if shutil.disk_usage(self.directory).free<required+16*1024**2:
                raise RuntimeError('Insufficient disk space for the complete GGA orbital grid')
            self.state=dict(identity=identity,complete=False,completed_points=0,blocks=[])
            _atomic_json(status,self.state)
        offset=0
        for record in self.state['blocks']:
            if record['start']!=offset or not offset<record['stop']<=self.state['completed_points']:
                raise ValueError('Invalid orbital-grid checkpoint ordering')
            for name,digest in record['sha256'].items():
                values=np.load(self.directory/name,mmap_mode='r')
                if _digest_array(values)!=digest:raise ValueError('Orbital-grid content checksum differs')
            offset=record['stop']
        if offset!=self.state['completed_points']:raise ValueError('Incomplete orbital-grid records')
        if self.state['complete']:
            if offset!=len(grids.weights):raise ValueError('Incomplete orbital-grid cache')
            return
        offset=0;controller=ThreadpoolController()
        for ao,mask,weight,coords in ni.block_loop(mol,grids,mol.nao,1,
                max_memory=1024,blksize=int(blocksize)):
            stop=offset+len(weight)
            if offset<self.state['completed_points']<stop:raise ValueError('Invalid orbital-grid block boundary')
            if stop>self.state['completed_points']:
                # Native AO evaluation occurs outside the BLAS-only scope.
                with controller.limit(limits=lib.num_threads(),user_api='blas'):
                    occupied=np.asarray([a@co for a in ao[:4]])
                    virtual=np.asarray([a@cv for a in ao[:4]])
                arrays={f'occ-{offset}.npy':occupied,f'vir-{offset}.npy':virtual,
                        f'kernel-{offset}.npy':kernel[:,:,offset:stop]*weight}
                digests={}
                for name,values in arrays.items():
                    if not np.isfinite(values).all():raise ValueError('Nonfinite orbital-grid data')
                    path=self.directory/name;temporary=path.with_suffix('.tmp.npy')
                    np.save(temporary,values);temporary.replace(path);digests[name]=_digest_array(values)
                self.state['blocks'].append(dict(start=offset,stop=stop,sha256=digests))
                self.state['completed_points']=stop;_atomic_json(status,self.state)
            offset=stop
        if offset!=len(grids.weights):raise ValueError('Incomplete native grid stream')
        self.state['complete']=True;_atomic_json(status,self.state)

    def apply(self,vectors):
        vectors=np.asarray(vectors)
        if vectors.ndim!=2 or vectors.shape[1]!=self.n or not np.isfinite(vectors).all():
            raise ValueError('Complete finite excitation vectors required')
        if np.iscomplexobj(vectors):
            values=self.apply(np.concatenate((vectors.real,vectors.imag)))
            return values[:len(vectors)]+1j*values[len(vectors):]
        result=np.zeros_like(vectors,dtype=np.result_type(vectors,float))
        groups=[];remaining=64*1024**2
        for first in range(0,len(vectors),4):
            subset=vectors[first:first+4]
            required=2*subset.size*subset.dtype.itemsize
            packed=_pack_gga_vectors(subset,self.no,self.nv) if required<=remaining else None
            if packed is not None:remaining-=required
            groups.append((first,subset,packed))
        def contract(record,workspaces,target=None):
            start=record['start']
            occupied=np.load(self.directory/f'occ-{start}.npy',mmap_mode='r')
            virtual=np.load(self.directory/f'vir-{start}.npy',mmap_mode='r')
            kernel=np.load(self.directory/f'kernel-{start}.npy',mmap_mode='r')
            block_result=np.zeros_like(result) if target is None else target
            for first,subset,packed in groups:
                work=workspaces.setdefault(len(subset),{})
                block_result[first:first+len(subset)]+=gga_mo_action(
                    occupied,virtual,kernel,subset,packed=packed,work=work)
            return block_result
        execution=os.environ.get('MATRIX_PYSCF_GGA_GRID_CONTRACTION','serial').lower()
        if execution not in ('serial','parallel'):
            raise ValueError('GGA grid contraction must be serial or parallel')
        from pyscf import lib
        workers=min(lib.num_threads(),len(self.state['blocks'])) if execution=='parallel' else 1
        if workers<=1:
            workspaces={}
            for record in self.state['blocks']:contract(record,workspaces,result)
            return result
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        from threading import local
        from threadpoolctl import ThreadpoolController
        from .df_tda import _BLAS_LOCK
        scratch=local()
        def worker(record):
            if not hasattr(scratch,'workspaces'):scratch.workspaces={}
            return contract(record,scratch.workspaces)
        # Bound both submitted blocks and output buffers. Ordered consumption
        # keeps exactly the original quadrature-block accumulation order.
        with _BLAS_LOCK,ThreadpoolController().limit(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=workers) as pool:
            records=iter(self.state['blocks'])
            pending=deque(pool.submit(worker,next(records)) for _ in range(workers))
            while pending:
                result+=pending.popleft().result()
                record=next(records,None)
                if record is not None:pending.append(pool.submit(worker,record))
        return result
