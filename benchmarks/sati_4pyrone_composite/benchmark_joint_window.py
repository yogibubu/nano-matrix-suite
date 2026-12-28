#!/usr/bin/env python3
"""Measure existing dense drivers on the saved connected molecular matrix."""
import argparse,json,os,resource,signal,socket,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('joint','overlay','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    if a.output.exists():raise FileExistsError(a.output)
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    affinity=sorted(os.sched_getaffinity(0))[:32];os.sched_setaffinity(0,affinity)
    import numpy as np
    from scipy.linalg import eigh
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits
    sys.path.insert(0,str(a.overlay))
    from matrix_trinity.vibronic_mkl import MKLSpectralBackend
    def expired(*_):raise TimeoutError('180 second dense-driver qualification budget')
    signal.signal(signal.SIGALRM,expired);signal.alarm(180)
    h=np.load(a.joint/'joint-matrix.npy',mmap_mode='r')[:4096,:4096]
    ceiling=30018.153744563646
    report=dict(matrix_file=str(a.joint/'joint-matrix.npy'),principal_rows=len(h),
        cpu_affinity=affinity,memory_gib=128,ceiling_cm=ceiling,measurements=[])
    reference=None;started=time.perf_counter()
    try:
        for driver,threads in [('evr',4),('evd',4),('evd',16),('evd',32),('mkl',32)]:
            before=time.perf_counter()
            try:
                with threadpool_limits(threads):
                    if driver=='mkl':
                        e,u=MKLSpectralBackend('/home/enzo/apps/psi4/lib/libmkl_rt.so',workers=threads).dense_window(csr_matrix(h),ceiling)
                    else:
                        options={'subset_by_value':[-np.inf,ceiling]} if driver=='evr' else {}
                        e,u=eigh(h,driver=driver,check_finite=False,**options)
                        if driver=='evd':
                            take=np.searchsorted(e,ceiling,side='right');e=e[:take];u=u[:,:take]
                elapsed=time.perf_counter()-before
                if reference is None:reference=e.copy()
                columns=np.linspace(0,len(e)-1,min(12,len(e)),dtype=int)
                residual=float(np.max(np.linalg.norm(h@u[:,columns]-u[:,columns]*e[columns],axis=0)))
                error=float(np.max(abs(e-reference))) if e.shape==reference.shape else None
                row=dict(driver=driver,threads=threads,seconds=elapsed,levels=len(e),
                    maximum_energy_difference_cm=error,maximum_sampled_residual_cm=residual,
                    passed=error is not None and error<1e-6 and residual<1e-6)
                del u
            except Exception as error:
                row=dict(driver=driver,threads=threads,failed=True,reason=str(error),seconds=time.perf_counter()-before)
            report['measurements'].append(row)
            a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(row),flush=True)
    finally:
        report['elapsed_seconds']=time.perf_counter()-started
        a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
