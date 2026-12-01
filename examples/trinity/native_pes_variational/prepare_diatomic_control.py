#!/usr/bin/env python3
"""Small scientific control using ARCHITECT's actual native radial kernel.

This is an analytic diatomic control, not an electronic calculation or an
accepted molecular force field. Run on Oracle; grids feed the general tool.
"""
import hashlib,json,socket,sys
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_reference import compile_native_reference_parameter
from matrix_chem.primitive_force_field import evaluate_primitive_functional_parameter
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity.native_pes_variational import NativeCartesianModalPotential,native_modal_displacements_angstrom,export_native_modal_grid
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
run=Path(sys.argv[1]).resolve();run.mkdir(parents=True,exist_ok=True)
r0=.741;de=.17;alpha=1.9;mass=1.007825
jet=[0.,0.,2*de*alpha**2,-6*de*alpha**3,14*de*alpha**4]
parameter=compile_native_reference_parameter('analytic_HH',(0,),'stretch',r0,jet,dissociation_energy=de,library_alpha=alpha)
parameter=replace(parameter,form='morse',parameters=(('D',de),('ALPHA',alpha),('R0',r0)),parameter_source='analytic Morse control of the existing native evaluator')
w=np.array([HESSIAN_EIGENVALUE_TO_CM*np.sqrt(2*jet[2]*BOHR_TO_ANGSTROM**2/mass)])
xyz=np.array([[-r0/2,0,0],[r0/2,0,0]])
modes=np.array([[[-1/np.sqrt(2),0,0],[1/np.sqrt(2),0,0]]])
frame=native_modal_displacements_angstrom(w,modes,np.array([mass,mass]))
fieldid='ZAFF_native_Morse_analytic_control'
certificate=dict(owner='ARCHITECT',field_identifier=fieldid,electronic_state='analytic_diatomic_control',status='analytic kernel control; not a molecular validation certificate',local_derivatives=jet,radial_asymptote_hartree=de,alpha_per_angstrom=alpha,functional_form=parameter.form,nonbonded_policy='NONE: two covalently bound atoms in an analytic control',mixed_terms='NONE: one-dimensional control')
cert=run/'field-evidence.json';cert.write_text(json.dumps(certificate,indent=2)+'\n')
provenance=dict(field_identifier=fieldid,electronic_state='analytic_diatomic_control',native_functional_form=parameter.form,reference_geometry_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),coordinate_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),field_certificate_sha256=hashlib.sha256(cert.read_bytes()).hexdigest(),full_native_potential=True,bare_quadratic_tail=False,polynomial_reexpansion=False)
def energy(geometry):return evaluate_primitive_functional_parameter(parameter,float(np.linalg.norm(geometry[1]-geometry[0])))[0]
potential=NativeCartesianModalPotential(xyz,frame,energy,0.,fieldid)
cases=[]
for width,points,cutoff in [(5.8,47,24),(6.,47,24),(6.,55,24),(6.,55,28)]:
 name=f'grid-L{width:g}-n{points}.npz'
 if not (run/name).exists():export_native_modal_grid(run/name,potential,w,half_width=width,grid_points=points,provenance=provenance)
 cases.append(dict(grid=name,maximum_total_quanta=cutoff))
request=dict(schema='matrix.trinity.native_pes_variational_request.v1',required_host='oracle',memory_gib=128,workers=4,scope='LOCAL_INITIAL_STATE',field_identifier=fieldid,electronic_state='analytic_diatomic_control',native_field_certificate=cert.name,cases=cases,output_directory='local-state',maximum_grid_points=100000,maximum_ho_states=1000,tolerances=dict(energy_cm=1e-3,wavefunction_loss=1e-8,outer_box_probability=1e-7,projection_loss=1e-6,grid_residual_cm=1e-5))
(run/'request.json').write_text(json.dumps(request,indent=2)+'\n')
print(run/'request.json')
