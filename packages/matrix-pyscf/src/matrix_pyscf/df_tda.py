"""Exact blocked MO exchange for the existing native density-fitted TDA action."""

from contextlib import nullcontext
import copy
import hashlib
import json
import mmap
from pathlib import Path
import shutil
from threading import RLock

import numpy as np

_BLAS_LOCK = RLock()


def _auxiliary_size(fitting):
    # Legacy PySCF wheels link native OpenMP kernels to a serial BLAS, while
    # the metric triangular solve uses SciPy's independently threaded BLAS.
    # Parallelize that solve without nesting threaded BLAS in native OpenMP.
    from threadpoolctl import ThreadpoolController
    control = ThreadpoolController()
    native_blas = [item for item in control.info()
                   if item.get('user_api') == 'blas'
                   and 'pyscf/lib/' in str(item.get('filepath', ''))]
    serial_native = bool(native_blas) and all(
        item.get('threading_layer') == 'disabled' for item in native_blas)
    if serial_native and getattr(fitting, '_cderi', None) is None:
        from pyscf import lib
        with _BLAS_LOCK, control.limit(limits=lib.num_threads(), user_api='blas'):
            return fitting.get_naoaux()
    return fitting.get_naoaux()


def _release_resident_pages(array):
    # Keep disk checkpoints and the OS file cache, without counting every MO
    # page as process-resident memory in PySCF's native working-space budget.
    mapping = getattr(array, '_mmap', None)
    if mapping is not None and hasattr(mapping, 'madvise') and hasattr(mmap, 'MADV_DONTNEED'):
        try:
            mapping.madvise(mmap.MADV_DONTNEED)
        except OSError:
            pass  # An optional execution optimization, never a data change.


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def _digest_array(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def exchange_terms(mean_field):
    """Use exactly the range-separated coefficients selected by native PySCF."""
    from pyscf.scf.hf import KohnShamDFT
    if not isinstance(mean_field, KohnShamDFT):
        return [(None, 1.)]
    ni = mean_field._numint
    is_hybrid = getattr(ni, 'is_hybrid_xc', None)
    if is_hybrid is None:
        is_hybrid = ni.libxc.is_hybrid_xc
    if not is_hybrid(mean_field.xc):
        return []
    omega, alpha, hybrid = ni.rsh_and_hybrid_coeff(mean_field.xc, mean_field.mol.spin)
    if omega == 0:
        return [(None, float(hybrid))]
    if alpha == 0:
        return [(-float(omega), float(hybrid))]
    if hybrid == 0:
        return [(float(omega), float(alpha))]
    return [(None, float(hybrid)), (float(omega), float(alpha-hybrid))]


def _mo_blocks(packed, occupied, virtual):
    # Reuse the same native transformation used by PySCF DF.ao2mo.
    from pyscf.ao2mo import _ao2mo
    no, nv = occupied.shape[1], virtual.shape[1]
    oo = _ao2mo.nr_e2(packed, occupied, (0, no, 0, no), aosym='s2', mosym='s1')
    vv = _ao2mo.nr_e2(packed, virtual, (0, nv, 0, nv), aosym='s2', mosym='s1')
    return oo.reshape(-1, no, no), vv.reshape(-1, nv, nv)


class DFExchangeTensor:
    """One exact fitted interaction, transformed once and read in bounded blocks."""

    def __init__(self, fitting, occupied, virtual, directory, *, signature, blocksize=32):
        if isinstance(blocksize, bool) or int(blocksize) != blocksize or blocksize < 1:
            raise ValueError('A positive integer auxiliary block size is required')
        self.blocksize = int(blocksize)
        if (np.iscomplexobj(occupied) or np.iscomplexobj(virtual)
                or np.ndim(occupied) != 2 or np.ndim(virtual) != 2
                or np.shape(occupied)[0] != np.shape(virtual)[0]
                or min(np.shape(occupied) + np.shape(virtual)) < 1
                or not np.isfinite(occupied).all() or not np.isfinite(virtual).all()):
            raise ValueError('Expected finite real occupied and virtual coefficient matrices')
        occupied = np.asarray(occupied, dtype=float, order='F')
        virtual = np.asarray(virtual, dtype=float, order='F')
        self.no, self.nv = occupied.shape[1], virtual.shape[1]
        from .df_checkpoint import native_ao_auxiliary_size
        naux = native_ao_auxiliary_size(fitting,directory,signature=signature)
        digest = hashlib.sha256()
        rows = 0
        for block in fitting.loop(self.blocksize):
            if np.iscomplexobj(block) or not np.isfinite(block).all():
                raise ValueError('Expected finite real fitted integrals')
            digest.update(memoryview(np.ascontiguousarray(block)).cast('B'))
            rows += len(block)
        if rows != naux:
            raise ValueError('The fitted auxiliary dimension changed')
        identity = dict(signature, occupied_sha256=_digest_array(occupied),
                        virtual_sha256=_digest_array(virtual),
                        fitted_integrals_sha256=digest.hexdigest(), naux=int(naux),
                        noccupied=self.no, nvirtual=self.nv, blocksize=self.blocksize,
                        schema='matrix.pyscf.df_tda_exchange.v1')
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = Path(directory) / key
        directory.mkdir(parents=True, exist_ok=True)
        status = directory / 'status.json'
        oo_path, vv_path = directory / 'oo.npy', directory / 'vv.npy'
        state = json.loads(status.read_text()) if status.exists() else None
        if state is not None and state['identity'] != identity:
            raise ValueError('The exchange cache belongs to another reference')
        complete = state is not None and state.get('complete', False)
        if not complete:
            if state is None:
                required = naux * (self.no**2 + self.nv**2) * 8
                if shutil.disk_usage(directory).free < required + 16 * 1024**2:
                    raise RuntimeError('Insufficient disk space for the exact MO exchange cache')
                oo = np.lib.format.open_memmap(oo_path, mode='w+', dtype=float,
                                               shape=(naux, self.no, self.no))
                vv = np.lib.format.open_memmap(vv_path, mode='w+', dtype=float,
                                               shape=(naux, self.nv, self.nv))
                state = dict(identity=identity, completed_rows=0, complete=False, blocks=[])
                _atomic_json(status, state)
            else:
                oo, vv = np.load(oo_path, mmap_mode='r+'), np.load(vv_path, mmap_mode='r+')
            if oo.shape != (naux, self.no, self.no) or vv.shape != (naux, self.nv, self.nv):
                raise ValueError('The exchange cache has incompatible tensor dimensions')
            verified = 0
            for record in state['blocks']:
                start, stop = record['start'], record['stop']
                if (start != verified or stop <= start or stop > state['completed_rows']
                        or _digest_array(oo[start:stop]) != record['oo_sha256']
                        or _digest_array(vv[start:stop]) != record['vv_sha256']):
                    raise ValueError('The partial exchange cache failed its content checksum')
                verified = stop
            if verified != state['completed_rows']:
                raise ValueError('The partial exchange checkpoint has missing blocks')
            offset = 0
            for block in fitting.loop(self.blocksize):
                stop = offset + len(block)
                if offset < state['completed_rows'] < stop:
                    raise ValueError('A partial exchange checkpoint has an invalid block boundary')
                if stop > state['completed_rows']:
                    first, second = _mo_blocks(block, occupied, virtual)
                    if not np.isfinite(first).all() or not np.isfinite(second).all():
                        raise ValueError('Nonfinite transformed exchange integrals')
                    oo[offset:stop], vv[offset:stop] = first, second
                    oo.flush(); vv.flush()
                    state['blocks'].append(dict(start=offset, stop=stop,
                        oo_sha256=_digest_array(first), vv_sha256=_digest_array(second)))
                    state['completed_rows'] = stop
                    _atomic_json(status, state)
                offset = stop
            if offset != naux:
                raise ValueError('Incomplete fitted integral stream')
            state['oo_sha256'] = _digest_array(oo)
            state['vv_sha256'] = _digest_array(vv)
            state['complete'] = True
            _atomic_json(status, state)
            del oo, vv
        self.oo = np.load(oo_path, mmap_mode='r')
        self.vv = np.load(vv_path, mmap_mode='r')
        if self.oo.shape != (naux, self.no, self.no) or self.vv.shape != (naux, self.nv, self.nv):
            raise ValueError('The completed exchange cache has incompatible dimensions')
        if complete and (_digest_array(self.oo) != state['oo_sha256']
                         or _digest_array(self.vv) != state['vv_sha256']):
            raise ValueError('The transformed exchange cache failed its content checksum')
        self.identity = identity
        self.directory = directory
        self.naux = int(naux)
        _release_resident_pages(self.oo)
        _release_resident_pages(self.vv)

    def apply(self, vectors):
        vectors = np.asarray(vectors)
        if (vectors.ndim != 3 or vectors.shape[1:] != (self.no, self.nv)
                or not np.isfinite(vectors).all()):
            raise ValueError('Expected finite occupied/virtual vector batches')
        from .native_df_exchange import use_compiled_exchange, compiled_exchange
        try:
            from pyscf import lib
            threads=lib.num_threads()
        except ImportError:
            threads=1
        work=len(vectors)*self.naux*self.no*self.nv*(self.no+self.nv)
        if use_compiled_exchange(threads,work):
            try:
                return compiled_exchange(self.oo,self.vv,vectors,threads=threads)
            finally:
                _release_resident_pages(self.oo)
                _release_resident_pages(self.vv)
        out = np.zeros_like(vectors, dtype=np.result_type(vectors, float))
        for start in range(0, self.naux, self.blocksize):
            stop = min(start + self.blocksize, self.naux)
            oo, vv = self.oo[start:stop], self.vv[start:stop]
            right = np.ascontiguousarray(vv.transpose(0, 2, 1)).reshape(-1, self.nv)
            for first in range(0, len(vectors), 4):
                last = min(first+4, len(vectors))
                count = last-first
                columns = np.ascontiguousarray(vectors[first:last].transpose(1, 0, 2)).reshape(self.no, -1)
                intermediate = np.matmul(oo, columns)
                left = np.ascontiguousarray(intermediate.reshape(
                    stop-start, self.no, count, self.nv).transpose(1, 2, 0, 3))
                product = left.reshape(self.no*count, -1) @ right
                out[first:last] += product.reshape(self.no, count, self.nv).transpose(1, 0, 2)
        _release_resident_pages(self.oo)
        _release_resident_pages(self.vv)
        return out


def _mo_transition_blocks(packed, occupied, virtual):
    from pyscf.ao2mo import _ao2mo
    coefficients=np.asarray(np.hstack((occupied,virtual)),order='F')
    no,nv=occupied.shape[1],virtual.shape[1]
    return _ao2mo.nr_e2(packed,coefficients,(0,no,no,no+nv),
                        aosym='s2',mosym='s1').reshape(-1,no*nv)


class DFCoulombTensor:
    """Exact fitted transition charges, with the existing atomic cache format."""

    def __init__(self,fitting,occupied,virtual,directory,*,signature,blocksize=32):
        if int(blocksize)!=blocksize or blocksize<1:
            raise ValueError('Positive auxiliary block size required')
        self.blocksize=int(blocksize)
        occupied,virtual=np.asarray(occupied),np.asarray(virtual)
        if (occupied.ndim!=2 or virtual.ndim!=2 or occupied.shape[0]!=virtual.shape[0]
                or min(occupied.shape+virtual.shape)<1 or np.iscomplexobj(occupied)
                or np.iscomplexobj(virtual) or not np.isfinite(occupied).all()
                or not np.isfinite(virtual).all()):
            raise ValueError('Finite real occupied and virtual coefficients required')
        self.n=occupied.shape[1]*virtual.shape[1]
        from .df_checkpoint import native_ao_auxiliary_size
        self.naux=native_ao_auxiliary_size(fitting,directory,signature=signature)
        digest=hashlib.sha256();rows=0
        for block in fitting.loop(self.blocksize):
            if np.iscomplexobj(block) or not np.isfinite(block).all():
                raise ValueError('Finite real fitted integrals required')
            digest.update(memoryview(np.ascontiguousarray(block)).cast('B'));rows+=len(block)
        if rows!=self.naux:raise ValueError('The fitted auxiliary dimension changed')
        self.identity=dict(signature,schema='matrix.pyscf.df_tda_coulomb.v1',
            occupied_sha256=_digest_array(occupied),virtual_sha256=_digest_array(virtual),
            fitted_integrals_sha256=digest.hexdigest(),naux=self.naux,
            n_excitations=self.n,blocksize=self.blocksize)
        key=hashlib.sha256(json.dumps(self.identity,sort_keys=True).encode()).hexdigest()
        self.directory=Path(directory)/key;self.directory.mkdir(parents=True,exist_ok=True)
        path=self.directory/'ov.npy';status=self.directory/'status.json'
        state=json.loads(status.read_text()) if status.exists() else None
        if state is not None and state['identity']!=self.identity:
            raise ValueError('The Coulomb cache belongs to another reference')
        if state is None:
            if shutil.disk_usage(self.directory).free<self.naux*self.n*8+16*1024**2:
                raise RuntimeError('Insufficient disk space for the exact MO Coulomb cache')
            values=np.lib.format.open_memmap(path,mode='w+',dtype=float,shape=(self.naux,self.n))
            state=dict(identity=self.identity,complete=False,completed_rows=0,blocks=[])
            _atomic_json(status,state)
        else:values=np.load(path,mmap_mode='r+' if not state['complete'] else 'r')
        if values.shape!=(self.naux,self.n):raise ValueError('Incompatible Coulomb cache dimensions')
        offset=0
        for saved in state['blocks']:
            start,stop=saved['start'],saved['stop']
            if (start!=offset or not start<stop<=state['completed_rows']
                    or _digest_array(values[start:stop])!=saved['sha256']):
                raise ValueError('The Coulomb cache failed its content checksum')
            offset=stop
        if offset!=state['completed_rows']:raise ValueError('Incomplete Coulomb cache records')
        if not state['complete']:
            offset=0
            for block in fitting.loop(self.blocksize):
                stop=offset+len(block)
                if offset<state['completed_rows']<stop:raise ValueError('Invalid Coulomb block boundary')
                if stop>state['completed_rows']:
                    transformed=_mo_transition_blocks(block,occupied,virtual)
                    if not np.isfinite(transformed).all():raise ValueError('Nonfinite transition charges')
                    values[offset:stop]=transformed;values.flush()
                    state['blocks'].append(dict(start=offset,stop=stop,sha256=_digest_array(transformed)))
                    state['completed_rows']=stop;_atomic_json(status,state)
                offset=stop
            if offset!=self.naux:raise ValueError('Incomplete fitted integral stream')
            state['complete']=True;_atomic_json(status,state)
        elif state['completed_rows']!=self.naux:raise ValueError('Incomplete Coulomb cache')
        self.values=np.load(path,mmap_mode='r');_release_resident_pages(self.values)

    def apply(self,vectors):
        vectors=np.asarray(vectors)
        if vectors.ndim!=2 or vectors.shape[1]!=self.n or not np.isfinite(vectors).all():
            raise ValueError('Complete finite excitation vectors required')
        if np.iscomplexobj(vectors):
            values=self.apply(np.concatenate((vectors.real,vectors.imag)))
            return values[:len(vectors)]+1j*values[len(vectors):]
        # A memory-mapped view needs no full tensor copy. Two BLAS calls avoid
        # repeated narrow products and output accumulation for auxiliary blocks.
        result=2*(vectors@self.values.T)@self.values
        _release_resident_pages(self.values)
        return result

    def apply_crossed_exchange(self,vectors,*,occupied,virtual):
        """B-block exchange from the same exact fitted OV charges.

        K_B(v)[i,a] = sum(P,j,b) B[P,i,b] v[j,b] B[P,j,a].
        This is the crossed exchange, without a hybrid-functional weight.
        """
        values=np.asarray(vectors)
        no,nv=int(occupied),int(virtual)
        if (min(no,nv)<1 or no*nv!=self.n or values.ndim!=3
                or values.shape[1:]!=(no,nv) or not np.isfinite(values).all()):
            raise ValueError('Complete finite occupied/virtual amplitudes required')
        if np.iscomplexobj(values):
            result=self.apply_crossed_exchange(np.concatenate([values.real,values.imag]),
                                               occupied=no,virtual=nv)
            return result[:len(values)]+1j*result[len(values):]
        factors=self.values.reshape(self.naux,no,nv)
        from .native_df_exchange import use_compiled_exchange,compiled_crossed_exchange
        from pyscf import lib
        threads=lib.num_threads();work=2*len(values)*self.naux*no*no*nv
        if use_compiled_exchange(threads,work,crossed=True):
            try:
                return compiled_crossed_exchange(factors,values,threads=threads)
            finally:
                _release_resident_pages(self.values)
        result=np.zeros_like(values,dtype=float)
        for start in range(0,self.naux,self.blocksize):
            block=np.asarray(factors[start:start+self.blocksize])
            for k,value in enumerate(values):
                result[k]+=np.matmul(np.matmul(block,value.T),block).sum(axis=0)
        _release_resident_pages(self.values)
        return result


def cached_df_action(mean_field, directory, *, blocksize=32):
    """Keep native J/XC and add back the algebraically identical MO exchange."""
    import pyscf
    from pyscf import lib, tdscf
    from threadpoolctl import ThreadpoolController
    from pyscf.df.df import DF
    from .tda_operator import _molecule_signature
    fitting = getattr(mean_field, 'with_df', None)
    if not isinstance(fitting, DF) or getattr(mean_field, 'only_dfj', False):
        raise ValueError('Cached exchange requires the native molecular DF J/K reference')
    coefficients = np.asarray(mean_field.mo_coeff)
    occupations = np.asarray(mean_field.mo_occ)
    if np.iscomplexobj(coefficients) or np.any((occupations != 0) & (occupations != 2)):
        raise ValueError('Cached exchange requires real closed-shell orbitals')
    occupied = np.asarray(coefficients[:, occupations == 2], order='F')
    virtual = np.asarray(coefficients[:, occupations == 0], order='F')
    terms = []
    signature = dict(molecule_sha256=_molecule_signature(mean_field.mol),
                     auxiliary_basis=repr(fitting.auxbasis), pyscf_version=pyscf.__version__)
    for omega, weight in exchange_terms(mean_field):
        if weight == 0:
            continue
        context = nullcontext(fitting) if omega is None else fitting.range_coulomb(omega)
        lib.logger.info(mean_field, 'Preparing exact DF exchange cache: omega=%s, weight=%g', omega, weight)
        with context as source:
            terms.append((weight, DFExchangeTensor(source, occupied, virtual, directory,
                         signature=dict(signature, range_separation_omega_bohr_inverse=omega),
                         blocksize=blocksize)))

    # The original reference is never patched. All modes share its exact
    # exchange; only the algebraic J/XC representation may be calibrated.
    import os
    requested=os.environ.get('MATRIX_PYSCF_GRID_BACKEND','manual').lower()
    if requested not in ('manual','native','mo','auto'):
        raise ValueError('Select manual, native, mo or auto for the grid backend')
    supported=(hasattr(mean_field,'_numint') and
               mean_field._numint._xc_type(mean_field.xc)=='GGA' and not mean_field.do_nlc())
    previous=None;profile=None;context=None;selector=None
    selection_status=dict(requested=requested,selected=None)
    if requested=='auto' and not supported:
        selection_status.update(selected='reference',reason='Native response retained for this functional')
    if requested=='auto' and supported:
        from .response_selection import contraction_profile
        profile,context,previous=contraction_profile(mean_field,directory)
        if previous is not None:selection_status=previous
    automatic=requested=='auto' and supported and previous is None
    force_mo=requested=='mo' or automatic or previous is not None and previous['selected']=='candidate'
    if requested=='mo' and not supported:raise ValueError('The MO grid backend requires a supported GGA')
    manual=requested=='manual'
    use_j=force_mo or manual and os.environ.get('MATRIX_PYSCF_DF_COULOMB_CACHE','0')=='1'
    use_xc=force_mo or manual and os.environ.get('MATRIX_PYSCF_MO_XC_CACHE','0')=='1' and supported
    coulomb=(DFCoulombTensor(fitting,occupied,virtual,directory,signature=signature,
                            blocksize=blocksize) if use_j else None)
    orbital_xc=None
    if use_xc:
        from .mo_xc import GGAOrbitalGridResponse
        orbital_xc=GGAOrbitalGridResponse(mean_field,directory)
    full_mo=coulomb is not None and orbital_xc is not None
    no,nv=occupied.shape[1],virtual.shape[1];n=no*nv
    diagonal=(np.asarray(mean_field.mo_energy)[occupations==0][None,:]
              -np.asarray(mean_field.mo_energy)[occupations==2][:,None]).ravel()
    without_exchange=None
    if not full_mo or automatic:
        private=copy.copy(mean_field)
        native_j=coulomb is None or automatic
        if orbital_xc is not None and not automatic:
            private._numint=copy.copy(mean_field._numint)
            def zero_xc(mol,grids,xc_code,dm0,dms,*args,**kwargs):return np.zeros_like(dms)
            private._numint.nr_rks_fxc_st=zero_xc
        def zero_k(mol=None,dm=None,hermi=1,omega=None):
            if dm is None:raise ValueError('A transition density is required')
            return np.zeros_like(dm)
        def j_without_k(mol=None,dm=None,hermi=1,with_j=True,with_k=True,omega=None):
            if dm is None:raise ValueError('A transition density is required')
            j=(mean_field.get_j(mol,dm,hermi=hermi,omega=omega) if native_j else np.zeros_like(dm)) if with_j else None
            return j,np.zeros_like(dm) if with_k else None
        private.get_jk=j_without_k
        private.get_j=mean_field.get_j if native_j else zero_k
        private.get_k=zero_k
        td=tdscf.TDA(private);td.singlet=True
        without_exchange,native_diagonal=td.gen_vind(private)
        if not np.array_equal(diagonal,native_diagonal):raise RuntimeError('The native excitation order differs')
    blas=ThreadpoolController()

    def corrected_base(vectors):
        result=vectors*diagonal if full_mo else np.asarray(without_exchange(vectors))
        if coulomb is not None or orbital_xc is not None:
            with _BLAS_LOCK,blas.limit(limits=lib.num_threads(),user_api='blas'):
                if coulomb is not None:result+=coulomb.apply(vectors)
                if orbital_xc is not None:result+=orbital_xc.apply(vectors)
        return result

    if automatic:
        from matrix_numerics.native import CalibratedAction
        from .response_selection import save_contraction_profile
        selector=CalibratedAction(without_exchange,corrected_base,
            on_selection=lambda diagnostics:save_contraction_profile(profile,context,diagnostics))
        selection_status=selector.diagnostics
        selection_status['requested']='auto'

    def batch(vectors):
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[1] != n or not np.isfinite(vectors).all():
            raise ValueError('Expected finite TDA vectors in the complete excitation order')
        if np.iscomplexobj(vectors):
            values = batch(np.vstack((vectors.real, vectors.imag)))
            return values[:len(vectors)] + 1j * values[len(vectors):]
        result=selector(vectors) if selector is not None else corrected_base(vectors)
        shaped = vectors.reshape(-1, no, nv)
        # Only MO BLAS calls occur in this scope: no nested native OpenMP work.
        with _BLAS_LOCK, blas.limit(limits=lib.num_threads(), user_api='blas'):
            for weight, tensor in terms:
                result -= weight * tensor.apply(shaped).reshape(-1, n)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite cached density-fitted TDA product')
        return result

    def apply(vector):
        vector = np.asarray(vector)
        if vector.shape != (n,):
            raise ValueError('Expected one complete occupied/virtual vector')
        return batch(vector[None])[0]

    apply.batch = batch
    apply.exchange_tensors = tuple(t for _, t in terms)
    apply.coulomb_tensor=coulomb
    apply.orbital_xc=orbital_xc
    metadata = dict(response_backend='native J/XC and exact cached MO DF exchange',
                    exchange_cache_bytes=sum((t.no**2+t.nv**2)*t.naux*8 for _, t in terms),
                    exchange_cache_terms=[dict(weight=w, **t.identity) for w, t in terms],
                    exchange_auxiliary_blocksize=blocksize)
    metadata['coulomb_contraction_backend']='native AO' if coulomb is None else 'exact cached MO transition charges'
    if coulomb is not None or orbital_xc is not None:
        metadata['response_backend']='native TDA with exact cached DF and grid contractions'
    metadata['xc_contraction_backend']='native AO grid' if orbital_xc is None else 'complete cached MO GGA grid'
    metadata['coulomb_cache_bytes']=0 if coulomb is None else coulomb.naux*coulomb.n*8
    from .native_df_exchange import use_compiled_exchange
    work=2*sum(t.naux*t.no*t.nv*(t.no+t.nv) for _,t in terms)
    metadata['exchange_contraction_backend']=(
        'compiled auxiliary-parallel BLAS' if use_compiled_exchange(lib.num_threads(),work)
        else 'NumPy blocked BLAS')
    def contraction_metadata():
        native_selected=(requested=='auto' and (not supported or
            selection_status.get('selected')=='reference'))
        values=dict(grid_backend_selection=dict(selection_status))
        if native_selected:
            values.update(coulomb_contraction_backend='native AO',xc_contraction_backend='native AO grid',
                          response_backend='native J/XC and exact cached MO DF exchange')
        else:
            values.update(coulomb_contraction_backend=metadata['coulomb_contraction_backend'],
                xc_contraction_backend=metadata['xc_contraction_backend'],response_backend=metadata['response_backend'])
        return values
    apply.contraction_metadata=contraction_metadata
    metadata.update(contraction_metadata())
    return apply, np.asarray(diagonal), metadata
