"""Physical default-SCF QM/QM derivative and acceptance controls.

H2 with a cut H--H bond is a transport qualification, not an accuracy benchmark.
The larger formaldehyde check explicitly retains the default-SCF Hessian guard.
"""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_link import QMScanBackend,QMBackendTerm
from matrix_link.optimizer import GeometryEvaluationService,OptimizerCoordinateModel,_prepare_resident_oniom_component,_evaluate_final_cartesian_hessian
OUT=Path(__file__).parent
B=1.8897261254578281
x=np.array([[0.,0.,0.],[.8,.04,.02]])
xyz=OUT/'h2.xyz';xyz.write_text('2\nQM/QM derivative transport control\nH 0 0 0\nH .8 .04 .02\n')
low=QMScanBackend(name='matrix_gfn2',electronic_state=1,tda_spectral_range_ev=30.)
high=QMScanBackend(name='matrix_gfn2',electronic_state=1,tda_spectral_range_ev=30.,matrix_gfn2_alpb_solvent='water')
spec=QMScanBackend(name='capped_subtractive',oniom_high_atoms=(0,),topology_bonds=((0,1),),
    composite_terms=tuple(QMBackendTerm(k,v,b) for k,v,b in zip(
        ('low_real','high_model','low_model'),(1.,1.,-1.),(low,high,low))))
model=OptimizerCoordinateModel(kind='cartesian',labels=tuple(map(str,range(6))),directions_angstrom=np.eye(6),metric_diagonal=np.ones(6))
service=GeometryEvaluationService(xyzin_path=xyz,run_dir=OUT/'native_transport_runtime',coordinate_model=model,backend=spec)
initial=service.evaluate(np.zeros(6),tag='initial',use_cache=False)
center=_evaluate_final_cartesian_hessian(service,initial,np.zeros(6),tag='analytic-final')
service.accept_electronic_state(center)
H=center.result.hessian_hartree_per_bohr2
refs=tuple(c.reference for c in (service._capped_subtractive_session.low_real_calculator,service._capped_subtractive_session.high_model_calculator,service._capped_subtractive_session.low_model_calculator))
v=np.random.default_rng(23).normal(size=6);v/=np.linalg.norm(v)
checks=[]
for h in (.002,.001,.0005):
    p=service.evaluate(h/B*v,tag='plus',use_cache=False,persist_cache=False)
    m=service.evaluate(-h/B*v,tag='minus',use_cache=False,persist_cache=False)
    row=dict(step_bohr=h,energy_gradient_error=float(abs((p.energy_hartree-m.energy_hartree)/(2*h)-v@center.result.gradient_hartree_per_bohr)),
        hessian_action_error=float(np.max(abs((p.result.gradient_hartree_per_bohr-m.result.gradient_hartree_per_bohr)/(2*h)-H@v))),
        minimum_apoc_overlap=min(c['state_assignment_overlap'] for r in (p,m) for c in r.result.execution['component_states']))
    checks.append(row);print(row,flush=True)
assert all(c.reference is ref for c,ref in zip((service._capped_subtractive_session.low_real_calculator,service._capped_subtractive_session.high_model_calculator,service._capped_subtractive_session.low_model_calculator),refs))
assert checks[-1]['hessian_action_error']<2e-5
assert checks[-1]['energy_gradient_error']<2e-6
result=dict(settings='All SCF defaults, no energy corrections; spectral window 30 eV on H2 to include its excitation',
    case='H2 cut-bond transport, native gas low / native ALPB-water high, all three terms excited',
    checks=checks,hessian_reciprocity=float(np.max(abs(H-H.T))),trial_references_unchanged=True)
# Nontrivial molecular first derivatives and an explicit default-SCF limitation.
y=np.array([[0.,0.,0.],[1.21,.02,.01],[-.59,.94,.03],[-.59,-.94,-.01]])
c=_prepare_resident_oniom_component(QMScanBackend(name='matrix_gfn2',electronic_state=1),('C','O','H','H'),y,topology_directory=OUT/'formaldehyde_runtime')
r=c.evaluate(y);c.accept(r)
w=np.random.default_rng(24).normal(size=12);w/=np.linalg.norm(w)
records=[]
for h in (.002,.001):
    p=c.evaluate(y+h/B*w.reshape(4,3));m=c.evaluate(y-h/B*w.reshape(4,3))
    records.append(dict(step_bohr=h,energy_gradient_error=float(abs((p.energy_hartree-m.energy_hartree)/(2*h)-w@r.gradient_hartree_per_bohr)),minimum_overlap=min(p.execution['state_assignment_overlap'],m.execution['state_assignment_overlap'])))
try:
    c.evaluate(y,compute_hessian=True)
except RuntimeError as error:
    guard=str(error)
else:
    guard='passed'
result['formaldehyde']=dict(gradient_checks=records,default_scf_hessian=guard,
    interpretation='default-SCF finite-difference energy noise does not qualify this larger Hessian; tolerances unchanged')
sf=_prepare_resident_oniom_component(QMScanBackend(name='matrix_gfn2',electronic_state=1,
    multiplicity=3,state_spin='spin-flip'),('C','O','H','H'),y,topology_directory=OUT/'sf_runtime')
s0=sf.evaluate(y);sf.accept(s0)
s1=sf.evaluate(y+np.arange(12).reshape(4,3)*1e-6)
result['spin_flip_smoke']=dict(case='distorted formaldehyde triplet reference',
    energy_hartree=s0.energy_hartree,selected_root=s1.execution['selected_electronic_state'],
    overlap=s1.execution['state_assignment_overlap'],
    scope='real open-shell energy/gradient and APOC continuation; no open-shell Hessian accuracy claim')
np.savez_compressed(OUT/'native_transport.npz',coordinates_angstrom=x,direction=v,hessian=H,gradient=center.result.gradient_hartree_per_bohr)
(OUT/'native_transport.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
