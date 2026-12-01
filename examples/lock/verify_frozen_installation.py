"""Build C++ wheels in isolated copies, install in a fresh venv, replay a spectrum."""
from __future__ import annotations
import argparse,hashlib,json,os,platform,shutil,subprocess,sys,tempfile,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    task=Path(tempfile.mkdtemp(prefix='lock-freeze-install-'));wheels=task/'wheels';wheels.mkdir()
    env=os.environ.copy();env.pop('PYTHONPATH',None);env.pop('MATRIX_HOME',None)
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    commands=[];started=time.perf_counter()
    def run(command,label):
        with (task/(label+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=task,env=env,stdout=log,stderr=subprocess.STDOUT)
        commands.append(dict(command=list(map(str,command)),returncode=result.returncode,log=str(task/(label+'.log'))))
        if result.returncode:raise RuntimeError(f'{label} failed: {task/(label+".log")}')
    try:
        sources=[]
        for name in ('matrix-core','matrix-numerics','matrix-chem','matrix-rovib'):
            target=task/name
            shutil.copytree(ROOT/'packages'/name,target,ignore=shutil.ignore_patterns('build','__pycache__','*.so','*.egg-info'))
            sources.append(str(target))
        run([sys.executable,'-m','pip','wheel','--wheel-dir',str(wheels),*sources,'pytest','jsonschema'],'build')
        run([sys.executable,'-m','venv',str(task/'venv')],'venv')
        python=task/'venv/bin/python'
        run([str(python),'-m','pip','install','--no-index','--find-links',str(wheels),
             'matrix-rovib==0.1.0rc8','pytest','jsonschema'],'install')
        check=task/'verify.py'
        check.write_text('''import importlib.util,json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import matrix_rovib,matrix_rovib._lock_native as native
root=Path(sys.argv[1]);output=Path(sys.argv[2])
assert "site-packages" in native.__file__
spec=importlib.util.spec_from_file_location("source_example",root/"examples/lock/acetone_qm_blind/run.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
seed,_=m._inputs(root/"examples/lock/acetone_qm_blind")
# The expected parameter point is reconstructed from the archived checkpoint.
spec=importlib.util.spec_from_file_location("consolidation",root/"examples/lock/consolidate_physical_methods.py")
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
with threadpool_limits(limits=1):
 surface,_,_=c.fitted_case({})
 solved=matrix_rovib.solve_lam_rotation(surface,j_values=range(7),lam_state_count=36,diagonalizer_backend="scipy",assembly_backend="compiled",workers=1)
expected=json.loads((root/"docs/reports/lock_closure_profile_after_20261019.json").read_text())["energies_MHz"]
error=max(float(np.max(abs(b.energies_MHz-np.array(expected[str(j)])))) for j,b in solved.blocks.items())
assert error<1.e-6,error
output.write_text(json.dumps(dict(import_path=matrix_rovib.__file__,native_extension=native.__file__,maximum_energy_difference_MHz=error,assembly_backends=solved.assembly_backends),indent=2))
''')
        run([str(python),str(check),str(ROOT),str(task/'spectrum.json')],'spectrum')
        run([str(python),'-m','pytest','-q','--import-mode=importlib',
             str(ROOT/'tests/test_matrix_lock_closure.py'),str(ROOT/'tests/test_matrix_lock_fixed_variational.py'),str(ROOT/'tests/test_matrix_lock_acetone_reference.py'),str(ROOT/'tests/test_matrix_lock_basis_qualification.py'),
             str(ROOT/'tests/test_matrix_lock_fourier_lam.py'),'-k','not test_cli_passes_fourier_and_k_controls_to_production_solver','--tb=short'],'tests')
        run([str(python),'-m','pip','check'],'dependencies')
        freeze=subprocess.check_output([str(python),'-m','pip','freeze'],env=env,cwd=task,text=True)
        result=dict(success=True,spectrum=json.loads((task/'spectrum.json').read_text()),tests=(task/'tests.log').read_text(),installed_packages=freeze,
            built_source_sha256={str(p.relative_to(task)):hashlib.sha256(p.read_bytes()).hexdigest()
                for name in ('matrix-core','matrix-numerics','matrix-chem','matrix-rovib')
                for p in [*(task/name/'src').rglob('*.py'),*(task/name/'src').rglob('*.cpp'),
                          *(task/name/'src').rglob('*.h'),task/name/'pyproject.toml',task/name/'setup.py'] if p.is_file()})
    except Exception as exc:result=dict(success=False,error=str(exc))
    result.update(schema='matrix.lock.frozen_installation.v1',commands=commands,workspace=str(task),seconds=time.perf_counter()-started,
        wheel_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in wheels.glob('*.whl')},
        host=dict(hostname=platform.node(),system=platform.system(),machine=platform.machine(),python=sys.version),
        scope='LOCK core: four declared packages with runtime dependencies, isolated wheel builds and a fresh venv on the recorded host. Suite CLI is covered in the checkout regression. This report does not qualify untested hosts or GitHub Actions.')
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('success','error','seconds','workspace','tests')}),flush=True)
    if not result['success']:raise SystemExit(1)
if __name__=='__main__':main()
