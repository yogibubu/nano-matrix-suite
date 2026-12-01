from pathlib import Path
import sys,json
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
from dataclasses import replace
import numpy as np
from matrix_rovib import read_lam_rotation_surface,SpinHyperfineModel,ElectronSpin
from matrix_rovib.general_lam_operator import GeneralLAMOperatorManifest,GeneralLAMOperatorTerm
from matrix_rovib.assignment_spin import _SpinContext,_parse
out=Path('build/lock_assignment_completion_20261020')
s=read_lam_rotation_surface('build/lock_initial_assignment_20261020/example/surface.npz')
m=SpinHyperfineModel(electron=ElectronSpin(two_S=1,isotropic_spin_rotation_MHz=20.))
manifest=GeneralLAMOperatorManifest({'x':.2},(GeneralLAMOperatorTerm(label='a2',parameter='x',rotation_word=(0,0),harmonics=(0,),functions=('constant',)),))
req=dict(operator_manifest=manifest.to_dict(),variables=[dict(name='x',path='operator.x',initial=.2,scale=1.)])
p=_parse(s,m,req)
a=_SpinContext(s,m,p,[.2],fs=[1,3],lam_states=1,operator_manifest=manifest)
req2=dict(variables=[dict(name='x',path='R.offset.0.0',initial=.2,scale=1.)]);p2=_parse(s,m,req2)
b=_SpinContext(s,m,p2,[.2],fs=[1,3],lam_states=1)
for f in [1,3]:
 np.testing.assert_allclose(a.reference['blocks'][f]['energies'],b.reference['blocks'][f]['energies'],atol=1e-9,rtol=0.)
 np.testing.assert_allclose(a.reference['blocks'][f]['derivatives'],b.reference['blocks'][f]['derivatives'],atol=1e-10,rtol=0.)
w=_SpinContext(replace(s,nuclear_spin_weights=(2.,)),m,[],[],fs=[1,3],lam_states=1)
for f,mat in w.reference['statistical_weights'].items():
 np.testing.assert_allclose(mat,np.eye(len(mat)),atol=1e-10,rtol=0.)
report=dict(general_operator_manifest_matches_physical_tensor=True,manifest_analytic_derivatives_match=True,native_nuclear_statistical_weights_preserved=True)
(out/'spin_operator_check.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
