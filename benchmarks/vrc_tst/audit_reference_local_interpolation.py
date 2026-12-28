from pathlib import Path
import sys,json,hashlib,socket
import numpy as np
import subprocess
assert socket.getfqdn().lower()=='mac-2.homenet.telecomitalia.it'
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
r=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211/reference')
sys.path.insert(0,str(r/'pair_runtime'))
from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
from matrix_kinetics.capture_pair_field import PairResidualInteraction
with np.load(r/'independent_capture/qm_observations.npz') as z:
 x,frames,y,held=(z[k] for k in ('xyz_angstrom','frames','observations','held'))
paths=[r/'pair_residual_scan_monotone/model.json',r/'pair_residual_all_pairs/model.json']
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
f=ScanCompletedPairInteraction.from_dict(json.loads(paths[0].read_text()))
parent=PairResidualInteraction.from_dict(json.loads(paths[1].read_text()))
assert f.potential_id=='4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
a=parent.predict_jets(x[held],frames[held]);b=f.predict_jets(x[held],frames[held])
chart=parent.chart;res=parent.residual;qq,jj=chart.jets(x[held]);dd=np.einsum('nka,nap->nkp',frames[held],jj)
# Do not assume the historical owner exposes the current envelope helper.
train=np.setdiff1d(np.arange(len(x)),held)
row=dict(schema='matrix.vrc.read-only-canonical-local-comparison.v1',models_unchanged=True,coefficient_solves=0,new_qm=0,
 training_count=len(train),excluded_count=len(held),potential_id=f.potential_id,
 parent_control_E=float(abs(a-y[held])[:,0].max()),parent_control_G=float(abs(a-y[held])[:,1:].max()),
 final_control_E=float(abs(b-y[held])[:,0].max()),final_control_G=float(abs(b-y[held])[:,1:].max()),
 original_local_completion_energy_max=float(abs(b-a)[:,0].max()),
 original_local_completion_gradient_max=float(abs(b-a)[:,1:].max()),
 chart=dict(kind='pair-distances',dimension=len(chart.pairs)),kernel_kind=res.matern_kind,
 kernel_length_angstrom=np.array(res.lengths).tolist(),envelope_power=res.envelope_power,
 kernel_fit_observations='physical energy and directional gradients, enveloped covariance in solve and prediction',
 local_scan_completion='acquired radial energies, radial slopes, four transverse derivatives, conservative compact supports',
 original_local_patch_count=len(f.patches),estimated_shepard_local_hessians_used=False,protected_sha256=hashes)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in hashes.items())
out=Path('/Users/vincenzobarone/CodexRuns/bane-shepard-hermite-20261211/canonical_local_comparison.json')
out.write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row))
