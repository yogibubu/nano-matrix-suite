#!/usr/bin/env python3
"""Prepare 4-pyrone observations for the general joint native ZAFF4 owner."""
from pathlib import Path
import sys,socket,json,hashlib,argparse,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.native_nonlocal_fit import run_native_nonlocal_protocol
from matrix_chem import BOHR_TO_ANGSTROM
p=argparse.ArgumentParser();p.add_argument('--state',choices=['S0','T1'],required=True);p.add_argument('--workers',type=int,default=16)
p.add_argument('--field-root',type=Path,default=ROOT/'native_zaff_4pyrone_cm5_20261023')
p.add_argument('--data-root',type=Path,default=ROOT/'native_zaff_4pyrone_20261023');p.add_argument('--run-label',default='zaff4-nonlocal');p.add_argument('--stable',action='store_true');p.add_argument('--calibration-extra-manifest',type=Path);p.add_argument('--validation-manifest',type=Path);a=p.parse_args()
if not a.run_label or Path(a.run_label).name!=a.run_label:raise ValueError('run label must be one directory name')
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
base=a.field_root.resolve();directory=base/a.state;source_directory=a.data_root.resolve()/a.state
inputs=directory/(a.run_label+'-inputs')
if inputs.exists():raise FileExistsError('calibration inputs must be a fresh directory')
parent_path=directory/'zaff2-native.json';parent=load_native_pic_field(parent_path)
if parent.metadata.get('population_method')!='PBE0/def2-SVP' or parent.metadata.get('population_protocol')!='apoc-electronic-analysis.v1':raise ValueError('KEYMAKER CM5 parent required')
with np.load(source_directory/'zaff4-observations.npz',allow_pickle=False) as d:
 observations={key:d[key] for key in d.files};reference=d['reference_angstrom'];metadata=json.loads(str(d['metadata_json']))
with np.load(source_directory/'reference-frame.npz',allow_pickle=False) as d:old_rotation=d['rotation'];old_reference=d['oracle_xyz']
with np.load(directory/'reference-frame.npz',allow_pickle=False) as d:rotation=d['rotation'];original=d['original_xyz'];new_reference=d['oracle_xyz']
if not np.allclose(rotation,old_rotation,atol=1e-12,rtol=0) or not np.allclose(reference,new_reference,atol=1e-12,rtol=0) or not np.array_equal(old_reference,reference):raise ValueError('source observation frame differs from the new CM5 parent')
transform=np.kron(np.eye(len(reference)),rotation.T)
holdouts=a.data_root.resolve()/'gdv_holdouts';manifest=json.loads((holdouts/'manifest.json').read_text())
extra=[]
if a.calibration_extra_manifest:
 extra=[r for r in json.loads(a.calibration_extra_manifest.read_text())['points'] if r['state']==a.state]
 manifest['points']+=extra
reference_result=holdouts/f'{a.state}_reference/result.npz'
with np.load(reference_result,allow_pickle=False) as d:
 qe0=float(d['energy_hartree']);qg0=transform@d['gradient_hartree_per_bohr'];qh0=transform@d['hessian_hartree_per_bohr2']@transform.T
n0=parent(reference);points=[];energies=[];gradients=[];hessians=[];names=[]
source_hashes={str(reference_result):hashlib.sha256(reference_result.read_bytes()).hexdigest()}
for record in manifest['points']:
 if record['state']!=a.state or record['mode_1based'] is None:continue
 xyz=reference+(np.array(record['xyz_angstrom'])-original)@rotation;delta=(xyz-reference).ravel()/BOHR_TO_ANGSTROM
 result=holdouts/record['name']/'result.npz';source_hashes[str(result)]=hashlib.sha256(result.read_bytes()).hexdigest()
 with np.load(result,allow_pickle=False) as d:
  qe=float(d['energy_hartree']);qg=transform@d['gradient_hartree_per_bohr'];qh=transform@d['hessian_hartree_per_bohr2']@transform.T
 # Composite finite-point observations retain the revDSD reference E/G/H and
 # the actual measured B3LYP anharmonic remainder. Only native ZAFF functions
 # are evaluated by the fitted PES; no Cartesian quadratic tail is added.
 energies.append(n0.energy_hartree+n0.gradient_hartree_per_bohr@delta+.5*delta@n0.hessian_hartree_per_bohr2@delta+qe-qe0-qg0@delta-.5*delta@qh0@delta)
 gradients.append(n0.gradient_hartree_per_bohr+n0.hessian_hartree_per_bohr2@delta+qg-qg0-qh0@delta)
 hessians.append(n0.hessian_hartree_per_bohr2+qh-qh0);points.append(xyz);names.append(record['name'])
inputs.mkdir()
np.savez_compressed(inputs/'local-observations.npz',**observations)
point_metadata=dict(schema='matrix.architect.nonlocal_egh_observations.v1',role='calibration',source_sha256=source_hashes,target_definition='B3LYP measured E/G/H with its central two-jet replaced by the revDSD vibrational two-jet; actual native fit, no quadratic runtime tail',point_names=names,independent_validation_manifest=str(a.validation_manifest or holdouts/'independent-validation-manifest.json'),reclassified_calibration_points=[r['name'] for r in extra],independent_validation_used_in_fit=False)
np.savez_compressed(inputs/'nonlocal-observations.npz',reference_angstrom=reference,coordinates_angstrom=points,energies_hartree=energies,gradients_bohr=gradients,hessians_bohr=hessians,point_names=np.array(names),metadata_json=json.dumps(point_metadata))
request=dict(schema='matrix.architect.zaff4_nonlocal_request.v2' if a.stable else 'matrix.architect.zaff4_nonlocal_request.v1',required_host='oracle',memory_gib=128,workers=a.workers,parent_field='../zaff2-native.json',observations='local-observations.npz',nonlocal_observations='nonlocal-observations.npz',output_directory='../'+a.run_label)
request_path=inputs/'request.json';request_path.write_text(json.dumps(request,indent=2)+'\n')
print(a.state,'starting general ZAFF4 joint owner with CM5:',len(points),'nonlocal calibration points;',len(observations['values_3_cm']),'cubic and',len(observations['values_4_cm']),'quartic observations',flush=True)
started=time.monotonic();report=run_native_nonlocal_protocol(request_path)
report.update(electronic_state=a.state,source_sha256=metadata['source_sha256'],calibration_points=names,elapsed_seconds=time.monotonic()-started,population_method=parent.metadata['population_method'],population_source_sha256=parent.metadata['population_source_sha256'],independent_validation_used_in_fit=False)
(directory/a.run_label/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2),flush=True)
if not report['local_and_nonlocal_gates_passed']:sys.exit(1)
