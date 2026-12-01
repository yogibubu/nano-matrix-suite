import sys,json
from pathlib import Path
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
import numpy as np
from matrix_rovib import read_lam_rotation_surface, build_assignment_exploration
from matrix_rovib.general_lam_operator import GeneralLAMOperatorManifest,GeneralLAMOperatorTerm
s=read_lam_rotation_surface('build/lock_initial_assignment_20261020/example/surface.npz')
def term(label,p,rotation,momentum=()):
 return GeneralLAMOperatorTerm(label=label,parameter=p,rotation_word=rotation,momentum_axes=momentum,harmonics=(0,),functions=('constant',))
m=GeneralLAMOperatorManifest(dict(shared=1.,pure=1.,mixed=1.),(term('shared-rigid','shared',(0,0)),term('shared-quartic','shared',(0,0,0,0)),term('pure-quartic','pure',(1,1,1,1)),term('mixed','mixed',(0,0,0,0),(0,))))
r=build_assignment_exploration(s,operator_manifest=m)
t={t.label:t.prefactor for t in r.operator_manifest.terms}
assert t=={'shared-rigid':1.,'shared-quartic':1.,'pure-quartic':0.,'mixed':1.}
assert np.all(r.surface.quartic_distortion_MHz==0.)
for f in ('potential_MHz','F_MHz','rho','R_MHz','dipole_au'):
 np.testing.assert_array_equal(getattr(s,f),getattr(r.surface,f))
assert np.any(s.quartic_distortion_MHz)
checks=dict(shared_parameter_group_preserved=True,mixed_LAM_operator_preserved=True,pure_quartic_suppressed=True,physical_core_preserved=True,input_surface_not_mutated=True)
Path('build/lock_initial_assignment_20261020/preservation.json').write_text(json.dumps(checks,indent=2)+'\n');print(checks)
