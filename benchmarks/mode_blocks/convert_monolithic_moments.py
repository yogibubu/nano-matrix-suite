"""Losslessly split a saved array into an explicitly unqualified journal.

The original archive is unchanged. Relabeling its row indices by a supplied
reference is bookkeeping only; fresh numerical qualification remains required.
"""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from requalify_cascade import atomic,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','arrays','model','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--rows-per-part',type=int,default=262144)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if a.rows_per_part<1:raise ValueError('Positive packet size required')
    a.output.mkdir(parents=True,exist_ok=True);journal=a.output/'bare_parts';journal.mkdir(exist_ok=True)
    inputs={str(q.resolve()):sha(q) for q in (a.source,a.model/'reference.npz',Path(__file__))}
    with np.load(a.source) as z:source_identity=str(z['identity'])
    with np.load(a.model/'reference.npz') as z:identity=str(z['identity']);n=len(z['states'])
    pairs=np.load(a.arrays/'pairs.npy',mmap_mode='r');orders=np.load(a.arrays/'orders.npy',mmap_mode='r')
    if pairs.shape!=(len(orders),2) or orders.shape[1:]!=(3,6):raise ValueError('Matching moment arrays required')
    config=dict(files=inputs,source_identity=source_identity,reference_identity=identity,rows=len(pairs),
        rows_per_part=a.rows_per_part,verified=False,scope='Lossless index conversion; not numerical qualification')
    target=a.output/'conversion.json'
    if target.exists() and json.loads(target.read_text())!=config:raise ValueError('Conversion inputs changed')
    atomic(target,config)
    for first in range(0,len(pairs),a.rows_per_part):
        pp=pairs[first:first+a.rows_per_part];oo=orders[first:first+a.rows_per_part]
        if np.any(pp<0) or np.any(pp>=n) or np.any(pp[:,0]>pp[:,1]):raise ValueError('Canonical endpoint outside reference')
        destination=journal/f'part_{first:09d}.npz'
        if destination.exists():
            with np.load(destination) as z:
                if str(z['identity'])!=identity:raise ValueError('Different reference identity')
                np.testing.assert_array_equal(z['pairs'],pp);np.testing.assert_array_equal(z['orders'],oo)
        else:
            pending=destination.with_suffix('.pending.npz')
            np.savez_compressed(pending,identity=identity,pairs=pp,orders=oo);pending.replace(destination)
        atomic(a.output/'status.json',dict(phase='converting-saved-arrays',rows=min(first+len(pp),len(pairs)),total_rows=len(pairs),verified=False))
    for path,digest in inputs.items():
        if sha(Path(path))!=digest:raise ValueError('Source changed during conversion')
    atomic(a.output/'status.json',dict(phase='conversion-complete-needs-qualification',rows=len(pairs),verified=False))


if __name__=='__main__':main()
