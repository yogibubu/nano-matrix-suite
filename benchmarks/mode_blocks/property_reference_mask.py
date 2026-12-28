"""Exact compact property masks from immutable dense reference Hamiltonians.

A streamed one-time preparation preserves explicit zero-coupling projectors and
all off-diagonal contacts used by the public property factory. It changes no
Hamiltonian, frequency, moment or resonance criterion.
"""
from pathlib import Path
from functools import lru_cache
import argparse,json,socket,zipfile
import numpy as np
from requalify_cascade import sha,atomic

SCHEMA='direct-property-mask-v1'


@lru_cache(maxsize=16)
def _reference_digest(path,size,mtime_ns,inode):
    return sha(Path(path))


def reference_digest(path):
    path=Path(path).resolve();s=path.stat()
    return _reference_digest(str(path),s.st_size,s.st_mtime_ns,s.st_ino)


def streamed_contacts(stream,indices,*,buffer_bytes=16*1024**2):
    version=np.lib.format.read_magic(stream)
    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
    else:raise ValueError('Unsupported Hamiltonian array format')
    indices=np.asarray(indices,np.int64)
    if shape!=(len(indices),len(indices)) or dtype.kind not in 'fc':raise ValueError('Square numerical reference Hamiltonian required')
    width=len(indices);rows=max(1,buffer_bytes//max(1,width*dtype.itemsize))
    for first in range(0,width,rows):
        count=min(rows,width-first);raw=stream.read(count*width*dtype.itemsize)
        if len(raw)!=count*width*dtype.itemsize:raise ValueError('Truncated Hamiltonian array')
        values=np.frombuffer(raw,dtype=dtype).reshape(count,width)
        if not np.all(np.isfinite(values)):raise ValueError('Nonfinite Hamiltonian')
        i,j=np.nonzero(abs(values)>1e-12);i=i+first
        if fortran:i,j=j,i
        keep=i!=j
        yield np.column_stack((indices[i[keep]],indices[j[keep]]))


def prepare_mask(model):
    model=Path(model);reference=model/'reference.npz';root=model/'property_mask';root.mkdir(exist_ok=True)
    metadata=root/'complete.json';before=reference_digest(reference)
    if metadata.exists():return load_mask(reference)
    parts=[]
    with np.load(reference) as ref,zipfile.ZipFile(reference) as archive:
        n=len(ref['states'])
        if 'explicit_resonance_pairs' in ref:
            pairs=np.asarray(ref['explicit_resonance_pairs'],np.int64).reshape(-1,2)
            parts.extend((pairs,pairs[:,::-1]))
        for k in range(int(ref['block_count'])):
            indices=np.asarray(ref[f'indices_{k}'],np.int64)
            if np.any(indices<0) or np.any(indices>=n) or len(np.unique(indices))!=len(indices):raise ValueError('Invalid block indices')
            with archive.open(f'h_{k}.npy') as stream:parts.extend(streamed_contacts(stream,indices))
    pairs=np.unique(np.concatenate(parts) if parts else np.empty((0,2),np.int64),axis=0)
    if np.any(pairs<0) or np.any(pairs>=n):raise ValueError('Mask contact outside catalog')
    pairs=pairs[pairs[:,0]!=pairs[:,1]]
    keys=pairs[:,0]*n+pairs[:,1];reverse=pairs[:,1]*n+pairs[:,0]
    if not np.all(np.isin(reverse,keys,assume_unique=True)):raise ValueError('Nonreciprocal reference exclusions')
    if reference_digest(reference)!=before:raise ValueError('Reference changed during mask preparation')
    target=root/'contacts.npy';pending=root/'contacts.pending.npy';np.save(pending,pairs);pending.replace(target)
    atomic(metadata,dict(schema=SCHEMA,reference_sha256=before,states=n,directed_contacts=len(pairs),
        threshold=1e-12,contacts_sha256=sha(target),preparation_code_sha256=sha(Path(__file__))))
    return pairs


def load_mask(reference):
    reference=Path(reference);root=reference.parent/'property_mask';metadata=root/'complete.json'
    if not metadata.exists():return None
    info=json.loads(metadata.read_text());target=root/'contacts.npy'
    if info['schema']!=SCHEMA or info['threshold']!=1e-12:raise ValueError('Property mask convention differs')
    if info['reference_sha256']!=reference_digest(reference):raise ValueError('Property mask belongs to another reference')
    if info['preparation_code_sha256']!=sha(Path(__file__)):raise ValueError('Property mask preparation code changed')
    if info['contacts_sha256']!=sha(target):raise ValueError('Property mask contacts changed')
    pairs=np.load(target)
    if pairs.shape!=(info['directed_contacts'],2) or pairs.dtype!=np.int64:raise ValueError('Invalid property mask shape')
    return pairs


def cached_contacts(ref):
    archive=getattr(ref,'zip',None);filename=getattr(archive,'filename',None)
    return load_mask(filename) if filename is not None else None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--compute-host',required=True);a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    import fcntl,time
    root=a.model/'property_mask';root.mkdir(exist_ok=True);lock=(root/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time();pairs=prepare_mask(a.model)
    print(json.dumps(dict(host=socket.gethostname(),directed_contacts=len(pairs),elapsed_s=time.time()-started,reference_unchanged=True)),flush=True)


if __name__=='__main__':main()
