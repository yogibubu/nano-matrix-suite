#!/usr/bin/env python3
"""Run the final paired HO8/HO12 control on Oracle with fixed resources."""
import datetime
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
RESULTS=Path(__file__).resolve().parent/'results'
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
status=RESULTS/'final_projection_control_status.json'
output=RESULTS/'t1_sparse_projection8_12_S0E42k_256_seed854011.json'
if status.exists() or output.exists():raise FileExistsError('preserve previous control evidence')
prefix='benchmarks/sati_4pyrone_composite/results/'
state=prefix+'t1_local_10_19_20_23_L6_grid47_ho12.npz'
qualification=prefix+'t1_local_10_19_20_23_qualification_ho12.json'
args=[sys.executable,'benchmarks/sati_4pyrone_composite/run_sparse_paired_basis_importance.py',
 '--reference-energy','42000','--expanded-energy','42000',
 '--reference-initial-state',state,'--reference-initial-modes','10','19','20','23',
 '--reference-initial-qualification',qualification,'--reference-initial-projection-cutoff','8',
 '--expanded-initial-state',state,'--expanded-initial-modes','10','19','20','23',
 '--expanded-initial-qualification',qualification,'--expanded-initial-projection-cutoff','12',
 '--maximum-moment-grid-entries','1000000000','--maximum-harmonic-pairs','60000000',
 '--proposal-from',prefix+'t1_sparse_add20_S0E42k_residual1024_seed853051.json',
 '--proposal-observable','expanded','--transfer-proposal',
 '--samples-per-replica','32','--replicas','8','--maximum-elapsed-seconds','1800',
 '--prepared-gaussian-generator',prefix+'sparse_sampling_gaussian_generator_original.npz',
 '--prepared-harmonic-diagonals',prefix+'sparse_sampling_harmonic_diagonals_original.npz',
 '--prepared-spectrum','42000',prefix+'s0_E42k_gaussian_spectrum_sliced',
 '--seed','854011','--output',str(output)]
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMBA_NUM_THREADS='4')
record=dict(status='running',started_utc=now(),host=socket.gethostname(),pid=os.getpid(),
 memory_limit_bytes=128*1024**3,args=args,production_sampling_qualified=False,
 full_molecular_rate_qualified=False)
with (RESULTS/'final_projection_control.log').open('x') as log:
 process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 record['child_pid']=process.pid;status.write_text(json.dumps(record,indent=2)+'\n')
 try:code=process.wait(timeout=2100)
 except subprocess.TimeoutExpired:
  process.terminate();process.wait(timeout=30);code=124
record.update(status='complete' if code==0 else 'incomplete; no convergence inferred',exit_code=code,finished_utc=now())
status.write_text(json.dumps(record,indent=2)+'\n')
