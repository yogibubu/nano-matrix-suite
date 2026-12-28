"""Preserve native PySCF AO fitting integrals without refactorizing them."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np


def _file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def native_ao_auxiliary_size(fitting,directory,*,signature):
    """Restore only native, absent AO data; never replace supplied fitting data."""
    from pyscf import lib
    from pyscf.df.df import DF
    from .df_tda import _auxiliary_size,_atomic_json
    if (os.environ.get('MATRIX_PYSCF_AO_DF_CHECKPOINT','0')!='1'
            or type(fitting) is not DF):
        return _auxiliary_size(fitting)
    present=fitting._cderi is not None
    if present and fitting.auxmol is None:
        return _auxiliary_size(fitting)  # Explicit fitting data have no native build provenance.
    identity=dict(signature,range_separation_omega_bohr_inverse=signature.get('range_separation_omega_bohr_inverse'),schema='matrix.pyscf.native_ao_fitting.v1',
                  integral_dataname=fitting._dataname)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    target=Path(directory)/'native-ao'/key;target.mkdir(parents=True,exist_ok=True)
    status=target/'status.json';path=target/'integrals.h5'
    if status.exists():
        state=json.loads(status.read_text())
        if state['identity']!=identity:
            raise ValueError('Native AO integral checkpoint belongs to another model')
        if present:return _auxiliary_size(fitting)
        if _file_sha256(path)!=state['file_sha256']:
            raise ValueError('Native AO integral checkpoint failed its content check')
        available=max(0.,fitting.max_memory-lib.current_memory()[0])*1e6*.9
        fitting._cderi=(lib.chkfile.load(str(path),fitting._dataname)
            if state.get('in_core',False) and state.get('nbytes',float('inf'))<=available else str(path))
        size=fitting.get_naoaux()
        if size!=state['naux']:raise ValueError('Native AO auxiliary dimension differs')
        return size
    size=_auxiliary_size(fitting)
    source=fitting._cderi;in_core=isinstance(source,np.ndarray)
    if in_core:required=source.nbytes
    else:
        source=Path(getattr(source,'name',source));required=source.stat().st_size
    if shutil.disk_usage(target).free<required+16*1024**2:
        lib.logger.info(fitting,'Retaining native AO integrals in memory; checkpoint disk space is insufficient')
        return size
    temporary=target/'integrals.tmp.h5'
    if temporary.exists():temporary.unlink()
    if isinstance(source,np.ndarray):lib.chkfile.save(str(temporary),fitting._dataname,source)
    else:shutil.copyfile(source,temporary)
    temporary.replace(path)
    _atomic_json(status,dict(identity=identity,naux=int(size),in_core=in_core,
        nbytes=int(required),file_sha256=_file_sha256(path)))
    return size
