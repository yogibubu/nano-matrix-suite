"""Atomic original-operator products for resumable shifted response solves.

Archived products supply an initial guess only. The caller must still check
its final solution with the complete original operator and unchanged tolerance.
"""
from pathlib import Path
from contextlib import contextmanager
import fcntl
import hashlib
import json
import numpy as np
from matrix_core.atomic_io import atomic_output_path, atomic_json_write


def _digest(value):
    value=np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape,value.dtype.str)).encode()+value.tobytes()).hexdigest()


def atomic_npz(path, **arrays):
    with atomic_output_path(path) as temporary:
        with temporary.open('wb') as stream:
            np.savez(stream, **arrays)


@contextmanager
def exclusive_response_run(directory):
    """Prevent duplicate producers before any orbital/integral cache writes."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'response.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


class ResponseActionArchive:
    """Single-writer, bounded archive; incompatible/corrupt states are rejected."""
    def __init__(self, directory, *, reference_sha256, operator_signature, dimension, capacity=64):
        for value in (reference_sha256, operator_signature):
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('Explicit reference and operator SHA256 fingerprints required')
        if any(isinstance(v,bool) or not isinstance(v,int) or v<1 for v in (dimension,capacity)):
            raise ValueError('Positive integer response dimension and capacity required')
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.lock=(self.directory/'writer.lock').open('a');self.closed=False
        try:
            fcntl.flock(self.lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.identity=dict(schema='matrix.pyscf.response_action_archive.v1',reference_sha256=reference_sha256,
                               operator_signature=operator_signature,dimension=dimension,capacity=capacity)
            self.path=self.directory/'index.json'
            self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(identity=self.identity,entries=[],next_sequence=0)
            if self.state['identity']!=self.identity:raise ValueError('Response archive belongs to another original operator')
            entries=self.state['entries'];sequence=self.state['next_sequence']
            if (not isinstance(entries,list) or len(entries)>capacity or isinstance(sequence,bool)
                    or not isinstance(sequence,int) or sequence<0):
                raise ValueError('Malformed response archive index')
            expected=[f'action-{k:08d}.npz' for k in range(max(0,sequence-capacity),sequence)]
            if [entry.get('file') for entry in entries]!=expected:
                raise ValueError('Incomplete or reordered response archive index')
            self.pairs=[]
            for entry in self.state['entries']:
                name=entry['file']
                if Path(name).name!=name:raise ValueError('Invalid response checkpoint filename')
                with np.load(self.directory/name,allow_pickle=False) as record:
                    vector,product=record['vector'],record['product']
                self._validate(vector,product)
                if _digest(vector)!=entry['vector_sha256'] or _digest(product)!=entry['product_sha256']:
                    raise ValueError('Response action checkpoint failed its checksum')
                self.pairs.append((vector,product))
        except BaseException:
            self.close();raise

    def _validate(self, vector, product):
        if any(np.shape(v)!=(self.identity['dimension'],) or not np.isfinite(v).all() for v in (vector,product)):
            raise ValueError('Finite response vectors in the retained original frame required')

    def append(self, vector, product):
        if self.closed:raise RuntimeError('Response action archive is closed')
        vector,product=np.asarray(vector),np.asarray(product);self._validate(vector,product)
        if not np.any(vector):return
        number=self.state['next_sequence'];name=f'action-{number:08d}.npz'
        atomic_npz(self.directory/name,vector=vector,product=product)
        entry=dict(file=name,vector_sha256=_digest(vector),product_sha256=_digest(product))
        entries=(self.state['entries']+[entry])[-self.identity['capacity']:]
        state=dict(identity=self.identity,entries=entries,next_sequence=number+1)
        # Publish references only after the complete data file exists. A crash
        # before this commit leaves an unreferenced file, never a partial state.
        atomic_json_write(self.path,state,allow_nan=False)
        obsolete={e['file'] for e in self.state['entries']}-{e['file'] for e in entries}
        self.state=state;self.pairs=(self.pairs+[(vector.copy(),product.copy())])[-self.identity['capacity']:]
        for old in obsolete:(self.directory/old).unlink(missing_ok=True)

    def initial_guess(self, rhs, shift):
        from matrix_numerics.sternheimer import shifted_product_initial_guess
        if not self.pairs:return None
        return shifted_product_initial_guess(np.asarray([p[0] for p in self.pairs]),
                    np.asarray([p[1] for p in self.pairs]),rhs,shift=shift)

    def close(self):
        if not getattr(self,'closed',True):
            self.lock.close();self.closed=True

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
