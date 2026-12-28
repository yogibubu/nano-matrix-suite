"""Read native state-resolved CAS exports from the Gaussian interface."""
from pathlib import Path
import re
import numpy as np


def read_printed_guga_ci(path):
    """Read native CSF labels and the explicitly printed part of each root."""
    text=Path(path).read_text()
    matches=re.findall(r'Configuration\s+(\d+) Symmetry\s+\d+\s+([01ab]+)',text)
    basis={int(i):s for i,s in matches}
    if not basis or set(basis)!=set(range(1,max(basis)+1)):
        raise ValueError('complete indexed native GUGA CSF basis required')
    marker='EIGENVALUES AND  EIGENVECTORS OF CI MATRIX'
    if marker not in text:raise ValueError('native FullDiag CI table required')
    section=text.rsplit(marker,1)[1]
    roots=list(re.finditer(r'^\s*\(\s*(\d+)\)\s+EIGENVALUE\s+([-\d.]+)',section,re.M))
    records=[]
    for j,root in enumerate(roots):
        block=section[root.end():roots[j+1].start() if j+1<len(roots) else len(section)]
        coefficients=[]
        # The remainder of the eigenvalue line can contain an excitation eV.
        for line in block.splitlines()[1:]:
            if not line.strip():
                if coefficients:break
                continue
            if not re.match(r'^\s*\(\s*\d+\)',line):break
            coefficients.extend((int(i)-1,float(c)) for i,c in
                re.findall(r'\(\s*(\d+)\)\s*([+-]?\d+\.\d+)',line))
        if not coefficients:raise ValueError('native CI root has no printed coefficient evidence')
        records.append(dict(state_id=int(root.group(1)),energy_hartree=float(root.group(2)),
            indices=np.array([i for i,c in coefficients]),coefficients=np.array([c for i,c in coefficients])))
    return tuple(basis[i] for i in sorted(basis)),tuple(records)


def read_native_cas_state(path):
    with Path(path).open() as stream:
        n,ncore,m,nstates,state,ne,nstr=map(int,stream.readline().split())
        energy,descriptor,kos,weight,s2=map(float,stream.readline().replace('D','E').split())
        values=np.fromstring(stream.read().replace('D','E'),sep=' ')
    sizes=[n*n,m*m,m**4,(m*(m+1)//2)*(m*(m+1)//2+1)//2,nstr*nstr,nstr]
    if len(values)!=sum(sizes) or not np.isfinite(values).all():
        raise ValueError('complete finite native CAS state export required')
    arrays=np.split(values,np.cumsum(sizes)[:-1]);strings=arrays[-1].astype(np.int64)
    if (np.any(strings!=arrays[-1]) or len(set(strings))!=nstr
            or any(int(s).bit_count()!=ne or not 0<=s<2**m for s in strings)):
        raise ValueError('native active-orbital determinant strings are inconsistent')
    ci=arrays[-2].reshape(nstr,nstr,order='F')
    if abs(np.sum(ci*ci)-1)>1e-8 or abs(s2)>1e-7:
        raise ValueError('a normalized pure-singlet CI reference is required')
    return dict(n=n,ncore=ncore,ncas=m,nstates=nstates,state=state,ne=ne,nstr=nstr,
        energy_hartree=energy,descriptor=descriptor,kos=kos,weight=weight,s2=s2,
        mo=arrays[0].reshape(n,n),ci=ci,strings=strings)
