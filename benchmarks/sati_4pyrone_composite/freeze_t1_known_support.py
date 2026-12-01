#!/usr/bin/env python3
"""Freeze a completed pilot catalogue before independent residual production."""
import hashlib
import argparse
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
RESULTS=Path(__file__).resolve().parent/'results'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--training-seeds',type=int,nargs='+',required=True,
    help='all streams that contributed to the catalogue selection; must be supplied explicitly')
parser.add_argument('--output',type=Path)
args=parser.parse_args()
reference=RESULTS/'t1_local_fitted_32k_seed61453.json'
key=json.loads(reference.read_text())['diagnostics']['persistent_model_key']
with sqlite3.connect(f'file:{RESULTS/"t1_local_observables.sqlite"}?mode=ro',uri=True) as connection:
    rows=connection.execute('SELECT occupations,anharmonic,harmonic FROM spectator_values_v1 WHERE model=? ORDER BY occupations',(key,)).fetchall()
states=np.array([np.frombuffer(row[0],dtype='<i8') for row in rows])
values=np.array([[row[1],row[2]] for row in rows])
output=args.output or RESULTS/f't1_local_known_support_{len(states)}.npz'
if output.exists():
    raise RuntimeError('frozen support already exists; do not replace production evidence')
np.savez_compressed(output,states=states,anharmonic=values[:,0],harmonic=values[:,1],model_key=np.array(key),training_seeds=np.array(args.training_seeds))
report=dict(schema='matrix.sati.frozen_spectator_support.v1',file=output.name,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),model_key=key,states=len(states),training_seeds=args.training_seeds,deterministic_sum_s_1=dict(zip(('anharmonic','harmonic'),(values.sum(axis=0)*GOLDEN_RULE_FACTOR).tolist())),frozen_before_residual_production=True,reference=reference.name)
output.with_suffix('.manifest.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
