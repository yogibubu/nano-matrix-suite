#!/usr/bin/env python3
"""Package existing measured observations and direct native-Hessian caches."""
from pathlib import Path
from itertools import combinations_with_replacement
import json,pickle,sys,socket,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import save_native_pic_field
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_gaussian.saddle_qff import read_gaussian_saddle_qff
from composite_frequency_fgr_proxy import B3_S0_FCHK,B3_T1_FCHK
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
for state,bpath in [('S0',B3_S0_FCHK),('T1',B3_T1_FCHK)]:
 directory=ROOT/'native_zaff_4pyrone_20261023'/state
 src,f,cfg,parent=pickle.load((directory/'zaff2.pkl').open('rb'))
 parent_path=directory/'zaff2-native.json'
 if not parent_path.exists():save_native_pic_field(parent_path,parent)
 log=next(bpath.parent.glob('*vpt2.log'));qff=read_gaussian_reduced_normal_qff(log)
 observed={3:qff.cubic_cm,4:qff.quartic_cm}
 if state=='T1':
  saddle=read_gaussian_saddle_qff(log,omitted_terms='printed_threshold_model',quartic_coverage='semidiagonal_model',allow_physical_reconstruction=True)
  observed={degree:{k:float(tensor[k]) for k in combinations_with_replacement(range(27),degree) if tensor[k]!=0} for degree,tensor in [(3,saddle.cubic_cm),(4,saddle.quartic_cm)]}
 report=json.loads((directory/'zaff3-local-fit.json').read_text())
 with np.load(directory/'native-baseline-modal-hessians.npz') as cache:
  dx=cache['dx'];central=cache['central'];points=cache['points']
 payload=dict(reference_angstrom=src.coordinates_angstrom,displacements_angstrom=dx,metadata_json=np.array(json.dumps(dict(schema='matrix.architect.sparse_modal_derivative_observations.v1',source_sha256=report['source_sha256'],unprinted_as_zero=False,derivative_geometry='original B3LYP geometry; tangent transported to revDSD reference',electronic_state=state,signed_B3LYP_mode_normalization='real physical derivatives and abs(frequency) coordinate scale' if state=='T1' else 'real Gaussian reduced normal coordinates'))))
 for degree,table in observed.items():
  keys=sorted(table);payload[f'indices_{degree}']=np.array(keys,int);payload[f'values_{degree}_cm']=np.array([table[k] for k in keys])
 np.savez_compressed(directory/'zaff4-observations.npz',**payload)
 parent_hash=hashlib.sha256(parent_path.read_bytes()).hexdigest()
 np.savez_compressed(directory/'zaff4-baseline-cache.npz',parent_sha256=np.array(parent_hash),displacements_angstrom=dx,central=central,points=points)
 request=dict(schema='matrix.architect.zaff4_native_request.v1',required_host='oracle',memory_gib=128,workers=4,parent_field=parent_path.name,observations='zaff4-observations.npz',baseline_cache='zaff4-baseline-cache.npz',output_directory='zaff4-keymaker')
 (directory/'zaff4-request.json').write_text(json.dumps(request,indent=2)+'\n')
 print(directory/'zaff4-request.json',flush=True)
