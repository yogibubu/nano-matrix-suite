"""Independent original-Fortran, frame and permutation checks on compute host."""
from full_metric_benchmark_common import require_compute_host
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np
from h2co_published_dipole import PublishedH2CODipole
from benchmark_full_metric_h2co import raw, BOHR


def qualify(source, output):
    host = require_compute_host(); output.mkdir(parents=True,exist_ok=True)
    dip = PublishedH2CODipole(source)
    executable = output/'published_dms.x'
    subprocess.run(['gfortran','-O2',str(source/'H2CO_DMS_2014.f90'),'-o',str(executable)],check=True)
    inputs = np.loadtxt(source/'H2CO_DMS_2014.inp')
    run = subprocess.run([str(executable)],input='\n'.join(' '.join(map(str,row[:6])) for row in inputs),
        capture_output=True,text=True,cwd=source,check=True)
    original = np.array([[float(v) for v in line.split()] for line in run.stdout.splitlines()])
    s = np.column_stack((inputs[:,2],inputs[:,0],inputs[:,1],np.deg2rad(inputs[:,3:])))[:,:6]
    computed = dip.symmetrized(s)
    fortran_error = float(np.max(abs(computed-original[:,6:])))
    example_error = float(np.max(abs(computed-np.loadtxt(source/'H2CO_DMS_2014.out')[:,6:])))
    rng = np.random.default_rng(701)
    internal = np.column_stack((rng.uniform(2.15,2.4,40),rng.uniform(1.85,2.3,(40,2)),
        rng.uniform(1.85,2.4,(40,2)),rng.uniform(-.4,.4,40)))
    x,_ = raw(internal); x*=BOHR
    d = dip.cartesian(x)
    u,_,vt = np.linalg.svd(rng.normal(size=(3,3))); rotation=u@vt
    rotation[:,0]*=np.linalg.det(rotation)
    rotational_error = float(np.max(abs(dip.cartesian(x@rotation)-d@rotation)))
    permutation_error = float(np.max(abs(dip.cartesian(x[:,[0,1,3,2]])-d)))
    reflection=np.diag([1.,-1.,1.])
    reflection_error=float(np.max(abs(dip.cartesian(x@reflection)-d@reflection)))
    eq=np.array([1.2033742,1.103774652,1.103774652,np.deg2rad(121.844),np.deg2rad(121.844),np.pi])
    equilibrium = dip.symmetrized(eq)[0]
    passed = bool(fortran_error<5.1e-7 and example_error<5.1e-7
        and max(rotational_error,permutation_error,reflection_error)<1e-10
        and abs(abs(equilibrium[0])-2.3778)<1e-4)
    report=dict(host=host,source_sha256=dip.sha256,original_fortran_max_error_D=fortran_error,
        archived_output_max_error_D=example_error,rotation_covariance_error_D=rotational_error,
        hydrogen_exchange_error_D=permutation_error,reflection_covariance_error_D=reflection_error,
        equilibrium_symmetrized_dipole_D=equilibrium.tolist(),passed=passed,
        source='Al-Refaie et al. MNRAS 448 1704 (2015), doi:10.1093/mnras/stv091; original journal supplementary archive')
    (output/'dipole_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not passed: raise ValueError('published dipole qualification failed')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();qualify(a.source.resolve(),a.output.resolve())
