"""Preserve an owned, running SciPy response solve before backend handoff.

Linux CPython/NumPy diagnostics only. Extend the already qualified native TDA
array reader; the response warm start uses SciPy's existing triangular solve.
No accepted tensor is manufactured from an unfinished response.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import struct
import subprocess
import time

import h5py
import numpy as np
from scipy.linalg import solve_triangular


def read_array(pid, address, rows=None):
    with open(f'/proc/{pid}/mem', 'rb', buffering=0) as mem:
        def read(at, count):
            value = os.pread(mem.fileno(), count, at)
            if len(value) != count:
                raise RuntimeError('Incomplete process-memory read')
            return value
        header = read(address, 80)
        ndim = struct.unpack_from('<i', header, 24)[0]
        if ndim not in (1, 2):
            raise RuntimeError('Expected a one/two-dimensional response array')
        dims = struct.unpack('<'+'q'*ndim, read(struct.unpack_from('<Q',header,32)[0],8*ndim))
        strides = struct.unpack('<'+'q'*ndim, read(struct.unpack_from('<Q',header,40)[0],8*ndim))
        descriptor = read(struct.unpack_from('<Q',header,56)[0],32)
        dtype = next((np.dtype(name) for name, tag in (('float64',b'fd'),('complex128',b'cD'))
                      if descriptor[24:26] == tag and
                      struct.unpack_from('<i',descriptor,28)[0] == np.dtype(name).num), None)
        if dtype is None:
            raise RuntimeError('Expected native float64 or complex128')
        shape = (min(rows,dims[0]),*dims[1:]) if rows is not None else dims
        fortran = ndim == 2 and strides == (dtype.itemsize,dims[0]*dtype.itemsize)
        if (min(shape) <= 0 or ndim == 2 and not fortran and strides != (dims[1]*dtype.itemsize,dtype.itemsize)
                or ndim == 1 and strides != (dtype.itemsize,)):
            raise RuntimeError('Unexpected response-array layout')
        stored_shape = dims if fortran else shape
        nbytes = int(np.prod(stored_shape))*dtype.itemsize
        if nbytes > 128*1024**2:
            raise RuntimeError('Refuse an oversized diagnostic read')
        pointer = struct.unpack_from('<Q',header,16)[0]
        out = np.frombuffer(read(pointer,nbytes),dtype=dtype).reshape(
            stored_shape,order='F' if fortran else 'C')[:shape[0]].copy()
        if read(address+16,48) != header[16:64] or not np.isfinite(out).all():
            raise RuntimeError('The stopped response array changed or contains nonfinite data')
        return out


def recover_iterate(x, vectors, hessenberg, rotated_rhs):
    """The same current-cycle correction as SciPy GMRES, without a new solve."""
    m = len(vectors)
    if m == 0:
        return np.array(x, copy=True)
    triangle = hessenberg[:m,:m].T
    rhs = rotated_rhs[:m]
    if np.any(np.diag(triangle) == 0):
        raise RuntimeError('Cannot recover a singular incomplete GMRES cycle')
    coefficients = solve_triangular(triangle, rhs, lower=False)
    error = np.linalg.norm(triangle@coefficients-rhs)/max(1.,np.linalg.norm(rhs))
    if not np.isfinite(error) or error > 1e-10:
        raise RuntimeError('The preserved triangular response correction did not qualify')
    value = x+coefficients@vectors
    if not np.isfinite(value).all():
        raise RuntimeError('Nonfinite response warm start')
    return value


def recover_gcrot_cycle(x, z, v, q, r, b, c, u, beta, shift,original_pairs=None):
    """Restore SciPy's existing partial FGMRES update and original A products."""
    from scipy.linalg import lstsq
    m=len(z)
    if (m<1 or v.shape!=(m+1,len(x)) or q.shape!=(m+1,m+1)
            or r.shape!=(m+1,m) or c.shape!=u.shape or c.shape[1]!=len(x)
            or b.shape[0]!=len(c) or b.shape[1]<m):
        raise RuntimeError('Incomplete recycled Arnoldi checkpoint')
    b=b[:,:m]
    y=lstsq(r[:m,:m],q[0,:m].conj(),check_finite=True)[0]*beta
    h=q@r
    ux=y@z-(b@y)@u
    cx=(h@y)@v
    norm2=float(np.vdot(cx,cx).real)
    if not np.isfinite(norm2) or norm2<=0:
        raise RuntimeError('Cannot restore a singular recycled correction')
    # Same normalized outer correction as SciPy GCROT, using r=beta*v[0].
    recovered=x+np.vdot(cx,beta*v[0])/norm2*ux
    fg_products=h.T@v+b.T@c-shift*z
    original_vectors,original_products=(u,c-shift*u) if original_pairs is None else original_pairs
    products=np.vstack((original_products,fg_products))
    vectors=np.vstack((original_vectors,z))
    if not np.isfinite(recovered).all() or not np.isfinite(products).all():
        raise RuntimeError('Nonfinite recycled response checkpoint')
    return recovered,vectors,products


def preserve_gcrot_cycle(pid,point,output,report,tensor):
    frames={name:re.search(r'^    '+name+r' \([^\n]+\)\n(.*?)(?=^    \S|\Z)',
                          report,re.M|re.S) for name in ('_fgmres','gcrotmk')}
    if any(v is None for v in frames.values()):
        raise RuntimeError('Wait for an original product inside the recycled Arnoldi cycle')
    inner,outer=(frames[k].group(1) for k in ('_fgmres','gcrotmk'))
    from scipy.sparse.linalg._isolve import _gcrotmk
    line=int(re.search(r'_fgmres \([^\n]+:(\d+)\)',report).group(1))
    if 'matvec(z)' not in Path(_gcrotmk.__file__).read_text().splitlines()[line-1]:
        raise RuntimeError('Wait for a recycled original-operator product')
    def field(frame,name):
        match=re.search(r'^\s+'+name+r': (.+)$',frame,re.M)
        if match is None or '...' in match.group(1):
            raise RuntimeError('Missing or truncated recycled checkpoint field '+name)
        return match.group(1)
    def array(frame,name):
        return read_array(pid,int(re.fullmatch(r'<numpy.ndarray at (0x[0-9a-f]+)>',
                                               field(frame,name)).group(1),16))
    def array_list(frame,name):
        pointers=re.findall(r'<numpy.ndarray at (0x[0-9a-f]+)>',field(frame,name))
        return [read_array(pid,int(p,16)) for p in pointers]
    x=array(outer,'x');z=np.asarray(array_list(inner,'zs'));v=np.asarray(array_list(inner,'vs'))
    pairs=array_list(outer,'CU')
    if len(pairs)%2:raise RuntimeError('Incomplete recycled pair list')
    c=np.asarray(pairs[::2]);u=np.asarray(pairs[1::2])
    laser=float(field(tensor,'laser_nm'));damping=float(field(tensor,'damping_hartree'))
    branch=int(field(tensor,'branch_index'));axis=int(field(tensor,'axis'))
    shift=(-1 if branch==0 else 1)*(45.5633525/laser+1j*damping)
    owner=re.search(r'^    RecycledShiftedResponse.solve \([^\n]+\)\n(.*?)(?=^    \S|\Z)',report,re.M|re.S)
    if owner is None:raise RuntimeError('No original-product owner in the recycled checkpoint')
    owner=owner.group(1)
    saved=array_list(owner,'checkpoint_pairs' if re.search(r'^\s+checkpoint_pairs:',owner,re.M) else 'initial_pairs')
    if not saved or len(saved)%2:raise RuntimeError('Missing original operator pairs')
    original_pairs=np.asarray(saved[::2]),np.asarray(saved[1::2])
    recovered,vectors,products=recover_gcrot_cycle(x,z,v,array(inner,'Q'),array(inner,'R'),
        array(inner,'B'),c,u,float(field(outer,'beta')),shift,original_pairs=original_pairs)
    previous=array_list(tensor,'response_vectors');current=array_list(tensor,'branch_vectors')
    if len(previous) not in (0,3) or len(current)!=axis or len(previous)//3!=branch:
        raise RuntimeError('The recycled response branch order is inconsistent')
    initial=np.zeros((2,3,len(x)),complex)
    if previous:initial[0]=previous
    for k,value in enumerate(current):initial[branch,k]=value
    initial[branch,axis]=recovered
    with h5py.File(point/'scf.chk','r',locking=False) as archive:
        values={k:np.asarray(archive['scf/'+k][()]) for k in ('mo_coeff','mo_occ','mo_energy','e_tot')}
    hashes={k:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for k,value in values.items()}
    no=int(np.count_nonzero(values['mo_occ']))
    if (hashes!=json.loads((point/'scf-qualified.json').read_text())['scf_array_sha256']
            or len(x)!=no*(values['mo_coeff'].shape[1]-no)):
        raise RuntimeError('The recycled checkpoint and frozen SCF differ')
    output.mkdir(parents=True)
    np.savez(output/'initial-vectors.npz',vectors=initial)
    np.savez(output/'operator-pairs.npz',vectors=vectors,products=products)
    record=dict(schema='matrix.pyscf.response_initial_vectors.v1',source_pid=pid,
        source='SciPy GCROT current cycle and original products',scf_array_sha256=hashes,
        geometry_sha256=hashlib.sha256((point/'geometry.json').read_bytes()).hexdigest(),
        laser_nm=laser,damping_hartree=damping,branch=branch,axis=axis,
        current_cycle_columns=len(z),source_columns=len(vectors),
        original_pairs_retained=True,transformed_gcrot_pairs_reused=False,
        source_restart_cycle=int(field(outer,'j_outer')),completed_components=len(previous)+len(current),
        initial_guess_only=True,accepted_response=False,operator_pairs_require_action_check=True,
        operator_pairs_sha256=hashlib.sha256((output/'operator-pairs.npz').read_bytes()).hexdigest(),
        initial_vectors_sha256=hashlib.sha256((output/'initial-vectors.npz').read_bytes()).hexdigest())
    (output/'initial-vectors.json').write_text(json.dumps(record,indent=2)+'\n')
    (output/'source-stack.txt').write_text(report)
    return record


def preserve_native_prefix(pid, point, output, report):
    """Keep every already computed native TDA Ritz pair, not only three roots."""
    match=re.search(r'^    eigh \(pyscf/tdscf/_lr_eig.py:.*?(?=^    TDA.kernel)',
                    report,re.M|re.S)
    if match is None:raise RuntimeError('No supported native TDA response frame')
    frame=match.group()
    arrays={name:read_array(pid,int(re.search(
        r'^\s+'+name+r': <numpy.ndarray at (0x[0-9a-f]+)>',frame,re.M).group(1),16))
        for name in ('xs','ax')}
    x,ax=arrays['xs'],arrays['ax']
    if (x.ndim!=2 or x.shape!=ax.shape or
            np.max(abs(x@x.conj().T-np.eye(len(x))))>1e-8):
        raise RuntimeError('The native TDA prefix is incomplete or nonorthonormal')
    with h5py.File(point/'scf.chk','r',locking=False) as archive:
        values={key:np.asarray(archive['scf/'+key][()])
                for key in ('mo_coeff','mo_occ','mo_energy','e_tot')}
    hashes={key:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for key,v in values.items()}
    if hashes != json.loads((point/'scf-qualified.json').read_text())['scf_array_sha256']:
        raise RuntimeError('The native TDA prefix and frozen SCF differ')
    nocc=int(np.count_nonzero(values['mo_occ']))
    if x.shape[1]!=nocc*(values['mo_coeff'].shape[1]-nocc):
        raise RuntimeError('The native TDA prefix has another excitation space')
    reference=json.loads((point.parents[2]/'reference.json').read_text())
    output.mkdir(parents=True)
    np.savez(output/'initial-vectors.npz',vectors=np.zeros((2,3,x.shape[1]),complex))
    np.savez(output/'operator-pairs.npz',vectors=x,products=ax)
    record=dict(schema='matrix.pyscf.response_initial_vectors.v1',source_pid=pid,
        source='complete computed native TDA prefix',source_columns=len(x),
        scf_array_sha256=hashes,geometry_sha256=hashlib.sha256((point/'geometry.json').read_bytes()).hexdigest(),
        laser_nm=reference['laser_nm'],damping_hartree=reference['damping_hartree'],
        initial_guess_only=True,accepted_response=False,completed_components=0,
        operator_pairs_require_action_check=True,
        operator_pairs_sha256=hashlib.sha256((output/'operator-pairs.npz').read_bytes()).hexdigest(),
        initial_vectors_sha256=hashlib.sha256((output/'initial-vectors.npz').read_bytes()).hexdigest())
    (output/'initial-vectors.json').write_text(json.dumps(record,indent=2)+'\n')
    (output/'source-stack.txt').write_text(report)
    return record


def main():
    if platform.node() not in ('oracle.sns.it','neo.sns.it'):
        raise RuntimeError('Run response checkpointing on the authorized Linux compute host')
    parser=argparse.ArgumentParser()
    parser.add_argument('--pid',type=int)
    parser.add_argument('--point',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--spy',type=Path)
    parser.add_argument('--hold',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        a=(np.arange(30.)+1j*np.arange(30.)).reshape(6,5)
        np.testing.assert_array_equal(read_array(os.getpid(),id(a),3),a[:3])
        b=np.arange(4.)
        np.testing.assert_array_equal(read_array(os.getpid(),id(b)),b)
        f=np.asfortranarray(a)
        np.testing.assert_array_equal(read_array(os.getpid(),id(f),3),f[:3])
        print('Native real/complex response-array reader passed',flush=True)
        return
    pid=args.pid; point=args.point.resolve(); output=args.output.resolve()
    if output.exists():
        raise RuntimeError('Preserve the previous response snapshot; choose a new output directory')
    proc=Path(f'/proc/{pid}')
    if proc.stat().st_uid != os.getuid():
        raise RuntimeError('The response process has another owner')
    command=proc.joinpath('cmdline').read_bytes().split(b'\0')
    if (b'point' not in command or not any(x.endswith((b'contact_raman_pyscf.py',b'contact_raman_pyscf_215.py',b'contact_raman_pyscf_215_recycled.py')) for x in command)
            or point.name != command[command.index(b'--band')+1].decode()+'-'+command[command.index(b'--side')+1].decode()
            or point.parent.name != command[command.index(b'--metal')+1].decode()
            or Path(command[command.index(b'point')+1].decode()).resolve() != point.parents[2]):
        raise RuntimeError('The target does not identify the authorized response point')
    old_stopped='\nState:\tT' in proc.joinpath('status').read_text()
    held=False; completed=False
    try:
        os.kill(pid,signal.SIGSTOP);held=True
        for _ in range(100):
            if '\nState:\tT' in proc.joinpath('status').read_text():break
            time.sleep(.01)
        else:raise RuntimeError('Could not freeze the response consistently')
        report=subprocess.run([str(args.spy),'dump','--nonblocking','-'+'l'*256,'--pid',str(pid)],check=True,capture_output=True,text=True).stdout
        gmres=re.search(r'^    gmres \([^\n]+:(\d+)\)\n(.*?)(?=^    \S|\Z)',report,re.M|re.S)
        tensor=re.search(r'^    (?:\w+\.)?PySCFIterativePolarizability.tensor \([^\n]+\)\n(.*?)(?=^    \S|\Z)',report,re.M|re.S)
        if tensor is not None and re.search(r'^    gcrotmk ',report,re.M):
            record=preserve_gcrot_cycle(pid,point,output,report,tensor.group(1))
            completed=True
            print(json.dumps(record,indent=2),flush=True)
            return
        if gmres is None and tensor is None:
            record=preserve_native_prefix(pid,point,output,report)
            completed=True
            print(json.dumps(record,indent=2),flush=True)
            return
        if gmres is None or tensor is None:
            raise RuntimeError('No supported incomplete native response solve in this snapshot')
        from scipy.sparse.linalg._isolve import iterative
        line=Path(iterative.__file__).read_text().splitlines()[int(gmres.group(1))-1].strip()
        if 'matvec(v[col,' not in line.replace(' ',''):
            raise RuntimeError('Wait for a response product inside the current Arnoldi cycle')
        frame=gmres.group(2); state=tensor.group(1)
        def integer(name):
            return int(re.search(r'^\s+'+name+r': (\d+)\s*$',frame,re.M).group(1))
        def pointer(name):
            return int(re.search(r'^\s+'+name+r': <numpy.ndarray at (0x[0-9a-f]+)>',frame,re.M).group(1),16)
        m=integer('col');n=integer('n')
        x=read_array(pid,pointer('x'))
        basis=read_array(pid,pointer('v'),m) if m else np.empty((0,n),complex)
        arnoldi=read_array(pid,pointer('v'),m+1)
        h=read_array(pid,pointer('h'),m) if m else np.empty((0,0),complex)
        s=read_array(pid,pointer('S'))
        rotations=read_array(pid,pointer('givens'),m) if m else np.empty((0,2),complex)
        def completed_vectors(name):
            text=re.search(r'^\s+'+name+r': (.+)$',state,re.M).group(1)
            if '...' in text:raise RuntimeError('The completed-vector diagnostic is truncated')
            return [read_array(pid,int(p,16)) for p in re.findall(r'<numpy.ndarray at (0x[0-9a-f]+)>',text)]
        previous=completed_vectors('response_vectors'); current=completed_vectors('branch_vectors')
        axis=int(re.search(r'^\s+axis: (\d+)\s*$',state,re.M).group(1))
        if len(previous) not in (0,3) or len(current)!=axis or axis not in (0,1,2):
            raise RuntimeError('The response-branch order is incomplete or inconsistent')
        initial=np.zeros((2,3,n),complex)
        if previous:initial[0]=previous
        branch=len(previous)//3
        for k,value in enumerate(current):initial[branch,k]=value
        initial[branch,axis]=recover_iterate(x,basis,h,s)
        with h5py.File(point/'scf.chk','r',locking=False) as archive:
            arrays={key:np.asarray(archive['scf/'+key][()]) for key in ('mo_coeff','mo_occ','mo_energy','e_tot')}
        fingerprints={key:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for key,value in arrays.items()}
        scf=json.loads((point/'scf-qualified.json').read_text())
        if fingerprints != scf['scf_array_sha256']:
            raise RuntimeError('The response and frozen SCF records differ')
        occupied=int(np.count_nonzero(arrays['mo_occ']))
        if n != occupied*(arrays['mo_coeff'].shape[1]-occupied):
            raise RuntimeError('The response excitation dimension differs')
        # Restore the original, unshifted products from the saved Arnoldi
        # relation. Reuse the exact preconditioner and normalization owners.
        products=None
        product_vectors=basis
        recycled_owner=re.search(r'^    RecycledShiftedResponse.solve \([^\n]+\)\n(.*?)(?=^    \S|\Z)',report,re.M|re.S)
        if recycled_owner is not None:
            # During final GMRES polishing preserve the actual original archive.
            # Its unfinished cycle still improves the initial iterate, but no
            # images are inferred by inverting a learned preconditioner.
            raw=re.search(r'^\s+checkpoint_pairs: (.+)$',recycled_owner.group(1),re.M)
            if raw is None or '...' in raw.group(1):
                raise RuntimeError('Missing or truncated original polishing archive')
            preserved=[read_array(pid,int(p,16)) for p in
                re.findall(r'<numpy.ndarray at (0x[0-9a-f]+)>',raw.group(1))]
            if not preserved or len(preserved)%2:
                raise RuntimeError('Incomplete original polishing products')
            product_vectors,products=np.asarray(preserved[::2]),np.asarray(preserved[1::2])
        elif m:
            from pyscf import scf as pyscf_scf
            from matrix_numerics.sternheimer import (
                spectral_diagonal_inverse, restored_gmres_products)
            import importlib.util
            driver=next(x for x in command if x.endswith((b'contact_raman_pyscf.py',b'contact_raman_pyscf_215.py',b'contact_raman_pyscf_215_recycled.py')))
            spec=importlib.util.spec_from_file_location('preserved_contact_driver',
                proc.joinpath('cwd').resolve()/driver.decode())
            owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
            roots=json.loads((point/'tda-qualified.json').read_text())
            u=owner.cached_preconditioner_vectors(point.parents[2],point,roots,pyscf_scf.chkfile.load)
            diagonal=(arrays['mo_energy'][arrays['mo_occ']==0][None,:]
                      -arrays['mo_energy'][arrays['mo_occ']==2][:,None]).ravel()
            laser=float(re.search(r'^\s+laser_nm: ([\d.eE+-]+)',state,re.M).group(1))
            damping=float(re.search(r'^\s+damping_hartree: ([\d.eE+-]+)',state,re.M).group(1))
            shift=(-1 if branch==0 else 1)*(45.5633525/laser+1j*damping)
            if u is None:
                inverse=lambda value:(diagonal+shift)*value
            else:
                inverse=spectral_diagonal_inverse(diagonal,np.asarray(roots['energies_hartree']),u,
                                                  shift=shift).inverse_action
            products=restored_gmres_products(arnoldi,h[:,:m+1],rotations,inverse,shift)
        metadata=dict(schema='matrix.pyscf.response_initial_vectors.v1',source_pid=pid,
            scf_array_sha256=fingerprints,geometry_sha256=hashlib.sha256((point/'geometry.json').read_bytes()).hexdigest(),
            laser_nm=float(re.search(r'^\s+laser_nm: ([\d.eE+-]+)',state,re.M).group(1)),
            damping_hartree=float(re.search(r'^\s+damping_hartree: ([\d.eE+-]+)',state,re.M).group(1)),
            branch=branch,axis=axis,current_cycle_columns=m,completed_components=len(previous)+len(current),
            source_inner_iterations=integer('inner_iter'),source_restart_cycle=integer('iteration'),
            initial_guess_only=True,accepted_response=False)
        output.mkdir(parents=True)
        np.savez(output/'initial-vectors.npz',vectors=initial)
        np.savez(output/'preserved-krylov.npz',x=x,basis=basis,hessenberg=h,
                 rotated_rhs=s,givens=rotations,arnoldi_basis=arnoldi)
        if products is not None:
            np.savez(output/'operator-pairs.npz',vectors=product_vectors,products=products)
            metadata['operator_pairs_sha256']=hashlib.sha256((output/'operator-pairs.npz').read_bytes()).hexdigest()
            metadata['operator_pairs_require_action_check']=True
            if recycled_owner is not None:
                metadata.update(source='original archive and GMRES polishing iterate',
                    source_columns=len(product_vectors),original_pairs_retained=True,
                    transformed_gcrot_pairs_reused=False)
        metadata['initial_vectors_sha256']=hashlib.sha256((output/'initial-vectors.npz').read_bytes()).hexdigest()
        (output/'initial-vectors.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (output/'source-stack.txt').write_text(report)
        completed=True
        print(json.dumps(metadata,indent=2),flush=True)
    finally:
        if held and not old_stopped and not (completed and args.hold):
            os.kill(pid,signal.SIGCONT)


if __name__=='__main__':main()
