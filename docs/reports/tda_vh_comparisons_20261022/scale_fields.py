"""Frozen FAST_XTB curvature transfer, controlled VH/VG, and FC/HT audit."""
from pathlib import Path
from collections.abc import Mapping
import argparse,ast,hashlib,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator,gfn2_scaling_observables
from matrix_architect.xtb_hessian_scaling import xtb_primitive_features,scale_primitive_hessian_geometric
from matrix_architect.xtb_hessian_corpus import _feature_value
from matrix_trinity.harmonic_field import transform_cartesian_hessian
p=argparse.ArgumentParser();p.add_argument('--environment',choices=['vacuum','water'],required=True);args=p.parse_args()
ENV=args.environment;DEST=OUT/ENV;DEST.mkdir(exist_ok=True)
REF=ROOT/'docs/reports/tda_vh_case_audit_20261022/pyrazine'/ENV
f=dict(np.load(REF/'root_1.npz'));electronic=np.load(REF/'electronic.npz');xyz=f['coordinates_bohr'];Q=f['Q'];n=Q.shape[1]
atoms=tuple(s.split()[0] for s in (REF/'geometry.xyz').read_text().splitlines()[2:]);masses=np.array([{'C':12.,'N':14.00307400443,'H':1.00782503223}[a] for a in atoms]);mass=np.repeat(masses,3)
assert np.max(abs(Q.T@(mass[:,None]*Q)-np.eye(n)))<1e-12
# Invoke the existing FAST_XTB campaign's exact primitive-pool function without
# importing its GUI/job-submission entry point. These are repository functions,
# not a reimplementation of their primitive selection.
source=OUT/'fast_xtb_campaign_source.py';tree=ast.parse(source.read_text())
functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('_sha256','_primitive_manifest')]
namespace=dict(Path=Path,np=np,math=math,json=json,hashlib=hashlib,Mapping=Mapping)
exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
# Explicit chemical connectivity of the archived atom-ordered pyrazine molecule.
# This graph is fixed across environments and states; no radius cutoff changes.
bonds=[[1,3],[1,5],[2,4],[2,5],[3,6],[4,6],[1,7],[2,8],[3,9],[4,10]]
topology=dict(entries=[dict(bonds=sorted(bonds),rings=[[1,5,2,4,6,3]])])
(DEST/'topology.json').write_text(json.dumps(topology,indent=2)+'\n')
manifest=namespace['_primitive_manifest'](DEST/'topology.json',atoms,(xyz/1.8897261254578281).tolist())
(DEST/'primitive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
calc=GFN2Calculator(atoms,alpb_solvent='water' if ENV=='water' else None,
    scf_energy_tolerance_hartree=1e-12,scf_wavefunction_tolerance_electron=1e-10,scf_mixer_tolerance=1e-10,maximum_scf_iterations=800)
ground=calc.evaluate(xyz/1.8897261254578281,compute_cm5=False,compute_bond_orders=True)
assert ground.converged
observables=gfn2_scaling_observables(atoms,xyz/1.8897261254578281,ground)
(DEST/'ground_descriptors.json').write_text(json.dumps(observables,indent=2)+'\n')
charges=np.array(observables['charges_electron']);mayer=np.zeros((len(atoms),len(atoms)))
for i,j,value in observables['mayer_bond_orders']:mayer[i-1,j-1]=mayer[j-1,i-1]=value
features=xtb_primitive_features(manifest,atoms,atoms,charges,mayer)
parameters=json.loads((OUT/'scaling_parameters.json').read_text());selection=parameters['selection']
logs=np.array([sum(c*_feature_value(feature,label) for c,label in zip(selection['log_factor_coefficients'],selection['labels'],strict=True)) for feature in features]);scales=np.exp(logs)
H0=electronic['H0'];left_inverse=Q.T*mass[None,:]
H1=H0+left_inverse.T@(f['F1']-f['F0'])@left_inverse
scaled={};checks=[]
for label,H,F in [('S0',H0,f['F0']),('S1',H1,f['F1'])]:
    transformed=transform_cartesian_hessian(H,xyz,masses,manifest)
    B=transformed.b_matrix;K=transformed.redundant_hessian.force_constants;J=B@Q
    assert transformed.redundant_hessian.primitive_rank==24
    recovery=float(np.max(abs(J.T@K@J-F)));assert recovery<1e-10,recovery
    correction=scale_primitive_hessian_geometric(K,scales)-K
    raw=F+J.T@correction@J;scaled[label]=.5*(raw+raw.T)
    assert min(np.linalg.eigvalsh(scaled[label]))>0
    checks.append(dict(state=label,rank=transformed.redundant_hessian.primitive_rank,recovery_max=recovery,
        raw_reciprocity=float(np.max(abs(raw-raw.T))),positive_modes=int(sum(np.linalg.eigvalsh(scaled[label])>0))))
(DEST/'primitive_factors.json').write_text(json.dumps(dict(parameters=selection,counts=manifest['counts'],features=features,
    factors=scales.tolist(),checks=checks,scope='S0 descriptors and frozen linear primitive tangent map, same factors for both local fields; native geometry, gradient, electronic gap and dipoles unchanged'),indent=2)+'\n')
np.savez_compressed(DEST/'force_fields.npz',F0_raw=f['F0'],F1_raw=f['F1'],F0_scaled=scaled['S0'],F1_scaled=scaled['S1'],Q=Q,gradient=f['gradient'],B=B,factors=scales)

loaded={}
for name,module in list(sys.modules.items()):
    file=getattr(module,'__file__',None)
    if name.startswith('matrix_') and file and Path(file).is_file():loaded[file]=hashlib.sha256(Path(file).read_bytes()).hexdigest()
(DEST/'scaling_source_hashes.json').write_text(json.dumps(loaded,indent=2)+'\n')
print(ENV,'scaling completed',flush=True)
