"""Isolated adapter to Wagner's unmodified published Supporting Information.

The original CC BY-NC 4.0 archive is a versioned regression fixture outside
production packages. Extracted source and compiled code remain a local cache.
This adapter does not relicense or incorporate the reference into production.
Calls run in a subprocess because the author's Fortran uses STOP on bad joins.
"""
from pathlib import Path
import ctypes,hashlib,json,subprocess,sys
import os
import platform
import shlex
import tempfile
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'tmp/pdfs/clary_benchmarks/wagner2013'
REFERENCE_ARCHIVE=ROOT/'tests/fixtures/wagner2013/jp409720s_si_002.zip'
ARCHIVE_SHA256='0fa8de9e8eda91a5d7ba311a07663fd8885d2b77d5280f9e856740f9002ad8d0'
SOURCE=CACHE/'code/paprob1.f'
SHA256='9c49335643e32cd5382f35eed6aab8156e9970c48dd37f33e1ecfb680fbfbd35'
# Preserve the conversion actually used by papprep/thetamaker. The legacy
# example driver's printed xff uses a different rounded literal, 0.00285194.
AUTHOR_KCAL_PER_CM=.00285914
PARAMETERS='v1 rho amass hwf d Db alfr alfb alfp dr dp ybr ybp zbr zbp zrb zpb headr headb headp fpia'.split()


def reference_source():
    """Restore only the exact published source, without replacing altered files."""
    if hashlib.sha256(REFERENCE_ARCHIVE.read_bytes()).hexdigest()!=ARCHIVE_SHA256:
        raise ValueError('published Wagner archive fingerprint differs')
    with zipfile.ZipFile(REFERENCE_ARCHIVE) as archive:
        source=archive.read('paprob1.f')
    if hashlib.sha256(source).hexdigest()!=SHA256:
        raise ValueError('published Wagner Fortran fingerprint differs')
    if SOURCE.exists():
        if SOURCE.read_bytes()!=source:
            raise ValueError('cached Wagner Fortran fingerprint differs')
    else:
        SOURCE.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=SOURCE.parent,delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(source)
        try:
            os.replace(temporary,SOURCE)
        finally:
            temporary.unlink(missing_ok=True)
    return SOURCE


def reference_compiler():
    """Use the explicitly selected GNU Fortran toolchain, or its default name."""
    return shlex.split(os.environ.get('FC') or 'gfortran')


def compile_reference():
    source=reference_source()
    compiler=reference_compiler()
    flags=['-O2','-std=legacy','-fPIC','-shared']
    build=dict(source_sha256=SHA256,compiler=compiler,flags=flags,
        compiler_version=subprocess.check_output([*compiler,'--version'],text=True),
        system=sys.platform,architecture=platform.machine())
    identity=hashlib.sha256(json.dumps(build,sort_keys=True).encode()).hexdigest()
    suffix='.dylib' if sys.platform=='darwin' else '.so'
    library=SOURCE.parent/('libpaprob1-'+identity[:16]+suffix)
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=SOURCE.parent) as folder:
            binary=Path(folder)/library.name
            subprocess.run([*compiler,*flags,str(source),'-o',str(binary)],
                check=True,capture_output=True)
            os.replace(binary,library)
        library.with_suffix(library.suffix+'.json').write_text(json.dumps(build,indent=2)+'\n')
    return library


def evaluate(*,barrier_cm,frequency_cm,C_cm,reverse_barrier_cm,energies_above_reactant_cm):
    if min(barrier_cm,frequency_cm,C_cm,reverse_barrier_cm)<=0:
        raise ValueError('positive physical forward/reverse barriers, local frequency and C required')
    if reverse_barrier_cm<barrier_cm-1e-8:
        raise ValueError('author code requires orientation in the exoergic direction')
    energies=np.asarray(energies_above_reactant_cm,float)
    if not np.all((energies>0)&(energies<barrier_cm)):
        raise ValueError('author reference adapter evaluates open subbarrier energies only')
    library=compile_reference()
    request=dict(library=str(library),v1=barrier_cm*AUTHOR_KCAL_PER_CM,
        rho=np.sqrt(reverse_barrier_cm/barrier_cm),amass=1.,hwf=frequency_cm,
        d=frequency_cm**2/(4*C_cm)*AUTHOR_KCAL_PER_CM,
        energies=(energies*AUTHOR_KCAL_PER_CM).tolist())
    worker=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker'],input=json.dumps(request),
        text=True,capture_output=True,timeout=60)
    payload=[line[len('RESULT_JSON:'):] for line in worker.stdout.splitlines() if line.startswith('RESULT_JSON:')]
    if worker.returncode or len(payload)!=1:
        raise RuntimeError('published Fortran rejected construction: '+worker.stdout[-1200:]+worker.stderr[-300:])
    result=json.loads(payload[0]);result['source_sha256']=SHA256
    result['author_conversion_kcal_per_cm']=AUTHOR_KCAL_PER_CM
    return result


def _worker(request):
    lib=ctypes.CDLL(request['library']);D=ctypes.c_double
    values={name:D(float(request.get(name,0.))) for name in PARAMETERS}
    lib.papprep_(*[ctypes.byref(values[name]) for name in PARAMETERS])
    arrays=[]
    for energy in request['energies']:
        args={**values,'egy':D(energy),'theta':D(),'prob':D(),'probc':D()}
        order='egy Db v1 rho headr headp headb zbr zbp zrb zpb theta fpia prob probc'.split()
        lib.thetamaker_(*[ctypes.byref(args[name]) for name in order])
        arrays.append([args[name].value for name in ['theta','prob','probc']])
    arrays=np.array(arrays)
    if not np.all(np.isfinite(arrays)) or np.any(arrays[:,0]<0):raise RuntimeError('invalid published action rows '+repr([(request['energies'][i],arrays[i].tolist()) for i in range(len(arrays)) if not np.all(np.isfinite(arrays[i])) or arrays[i,0]<0][:5]))
    result=dict(theta=arrays[:,0].tolist(),probability=arrays[:,1].tolist(),
        threshold_probability=arrays[:,2].tolist(),parameters={key:value.value for key,value in values.items()})
    print('RESULT_JSON:'+json.dumps(result),flush=True)

if __name__=='__main__':_worker(json.loads(sys.stdin.read()))
