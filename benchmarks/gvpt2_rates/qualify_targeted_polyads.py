"""Short molecule-independent qualification of production targeted polyads."""
from pathlib import Path
from itertools import permutations
import argparse
import hashlib
import json
import sys
import tempfile

import numpy as np

CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.targeted_polyads import (
    refine_targeted_polyads,CubicDressedWorkspace,CanonicalGVPT2Workspace,TargetedPolyadConvergenceError,
)
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,solve_sonic_gvpt2_adaptive
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def modal_field(w,cubic=None,*,constant=0.,coverage='complete'):
    w=np.asarray(w,float)
    g=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    n=len(w)
    cubic=np.zeros((n,)*3) if cubic is None else cubic
    return SonicVPT2Input(np.diag((w/HESSIAN_EIGENVALUE_TO_CM)**2),
        np.einsum('ijk,i,j,k->ijk',cubic,g,g,g)/CM_PER_HARTREE,np.zeros((n,)*4),
        np.eye(n),np.zeros((n,)*3),np.zeros((n,)*4),constant,coverage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report={}
    diagonal=np.array([0.,10.,20.,34.,50.,70.])
    h=np.diag(diagonal).astype(complex)
    for i in range(6):
        for j in range(i):
            h[i,j]=(.4 if i-j==1 else .03)*np.exp(1j*.27*(i+j))
            h[j,i]=h[i,j].conjugate()
    def callbacks(matrix):
        def build(states):
            idx=[s[0] for s in states]
            return matrix[np.ix_(idx,idx)]
        def external(states,columns,eigenvalues):
            idx=[s[0] for s in states]
            return {(q,):(matrix[q,idx]@columns)/(eigenvalues-matrix[q,q].real)
                    for q in range(6) if q not in idx}
        return build,external
    build,external=callbacks(h)
    controls=dict(energy_tolerance_cm=1e-9,wavefunction_tolerance=1e-8,
        external_amplitude_tolerance=1e-10,maximum_states=6,maximum_quanta=5,
        maximum_iterations=12,batch_size=1,identity={'reference':'complex-six-state'})
    inputs=([{(0,)},{(2,)}],[(0,),(2,)])
    solved=refine_targeted_polyads(*inputs,build,external,**controls)
    assert solved['converged'],solved['reason']
    values=np.array([row['energy_cm'] for row in solved['tracked_states']])
    report['exact_complex_matrix_energy_error_cm']=float(np.max(abs(values-np.linalg.eigvalsh(h)[[0,2]])))
    assert report['exact_complex_matrix_energy_error_cm']<1e-10
    phase=np.exp(1j*np.array([.1,.8,-.3,.2,.6,-.4]))
    bg,eg=callbacks(phase[:,None]*h*phase.conj()[None,:])
    changed=refine_targeted_polyads(*inputs,bg,eg,**controls)
    report['complex_phase_energy_error_cm']=float(np.max(abs(np.array([r['energy_cm'] for r in changed['tracked_states']])-values)))
    assert changed['converged'] and report['complex_phase_energy_error_cm']<1e-10
    with tempfile.TemporaryDirectory() as directory:
        checkpoint=Path(directory)/'resume.json'
        calls=[0]
        def interrupted(states):
            calls[0]+=1
            if calls[0]==3:
                raise RuntimeError('deliberate interruption')
            return build(states)
        try:
            refine_targeted_polyads(*inputs,interrupted,external,checkpoint_path=checkpoint,**controls)
        except RuntimeError:
            pass
        assert checkpoint.exists()
        resumed=refine_targeted_polyads(*inputs,build,external,checkpoint_path=checkpoint,**controls)
        report['resume_energy_error_cm']=float(np.max(abs(np.array([r['energy_cm'] for r in resumed['tracked_states']])-values)))
        assert resumed['converged'] and resumed['resumed'] and report['resume_energy_error_cm']<1e-10
        try:
            refine_targeted_polyads(*inputs,build,external,checkpoint_path=checkpoint,**dict(controls,identity={'reference':'different'}))
        except ValueError:
            report['wrong_checkpoint_identity_rejected']=True
        else:
            raise AssertionError('wrong checkpoint identity accepted')
    with tempfile.TemporaryDirectory() as directory:
        checkpoint=Path(directory)/'budget.json'
        limited=refine_targeted_polyads(*inputs,build,external,checkpoint_path=checkpoint,
                                      **dict(controls,maximum_iterations=1))
        assert not limited['converged']
        continued=refine_targeted_polyads(*inputs,build,external,checkpoint_path=checkpoint,**controls)
        assert continued['converged'] and continued['resumed']
        report['increased_budget_resume_error_cm']=float(np.max(abs(np.array([r['energy_cm'] for r in continued['tracked_states']])-values)))
        assert report['increased_budget_resume_error_cm']<1e-10
        assert continued['history'][1]['energy_change_cm'] is None
        report['unchanged_support_recheck_cannot_certify_convergence']=True
    guarded=refine_targeted_polyads(*inputs,build,external,**dict(controls,maximum_quanta=2))
    assert not guarded['converged'] and guarded['reason']=='quantum_boundary_with_significant_target_correction'
    report['quantum_guard']=guarded['reason']
    h3=np.array([[0.,1.,.3],[1.,0.,.3],[.3,.3,5.]])
    def coherent_matrix(states):
        ids=[s[0] for s in states]
        return h3[np.ix_(ids,ids)]
    def coherent_external(states,columns,energies):
        return {(2,):(h3[2,[s[0] for s in states]]@columns)/(energies-5.)}
    cancelled=refine_targeted_polyads([{(0,),(1,)}],[(0,)],coherent_matrix,coherent_external,
        maximum_states=3,maximum_quanta=2)
    assert cancelled['converged'] and abs(cancelled['tracked_states'][0]['energy_cm']+1.)<1e-12
    assert cancelled['history'][-1]['maximum_external_amplitude']<1e-14
    report['coherent_cancellation_preserved']=True
    field=modal_field([500.,1005.],constant=7.)
    options=dict(target_states=((0,0),(1,0),(0,1)),maximum_states=128)
    baseline=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy='gdv')
    fixed=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy='gdv',targeted_polyad_options=options)
    adaptive=solve_sonic_gvpt2_adaptive(field,seed_states=((1,0),(0,1)),energy_tolerance_cm=.01,
        max_total_quanta=2,resonance_policy='gdv',targeted_polyad_options=options)
    report['fixed_public_solver_error_cm']=float(np.max(abs(baseline.energies_cm-fixed.energies_cm)))
    report['adaptive_public_fundamentals_error_cm']=float(np.max(abs(baseline.fundamentals_cm-adaptive.fundamentals_cm)))
    report['constant_pseudopotential_error_cm']=abs(fixed.zero_point_cm-baseline.zero_point_cm)
    assert max(report[key] for key in ('fixed_public_solver_error_cm','adaptive_public_fundamentals_error_cm','constant_pseudopotential_error_cm'))<1e-10
    try:
        CubicDressedWorkspace(modal_field([500.],coverage='semidiagonal'))
    except ValueError:
        report['implicit_reduced_quartics_rejected']=True
    else:
        raise AssertionError('implicit incomplete quartic model accepted')
    w=[500.,995.,1490.]
    cubic=np.zeros((3,)*3)
    for indices,coefficient in [((0,0,1),20.),((0,1,2),12.)]:
        for order in set(permutations(indices)):
            cubic[order]=coefficient
    field=modal_field(w,cubic)
    try:
        solve_sonic_gvpt2(field,max_quanta=2,resonance_policy='gdv',targeted_polyad_options=dict(
            target_states=((0,0,1),),maximum_quanta=4,maximum_states=100,maximum_iterations=1,batch_size=1))
    except TargetedPolyadConvergenceError as exc:
        report['production_partial_spectrum_rejected']=exc.result['reason']
        assert not exc.result['converged']
    else:
        raise AssertionError('unconverged production spectrum accepted')
    nontrivial=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy='gdv',targeted_polyad_options=dict(
        target_states=((0,0,1),),maximum_quanta=4,maximum_states=100,maximum_iterations=12,batch_size=1))
    last=nontrivial.diagnostics['targeted_polyad_refinement']['history'][-1]
    assert (nontrivial.diagnostics['targeted_polyad_refinement']['reason']=='no_external_corrections'
            or last['energy_change_cm']<=.01 and last['wavefunction_change']<=.01)
    report['public_fermi_closure']=dict(reason=nontrivial.diagnostics['targeted_polyad_refinement']['reason'],iterations=last['iteration'],states=last['states'],
                                      energy_change_cm=last['energy_change_cm'],wavefunction_change=last['wavefunction_change'])
    workspace=CanonicalGVPT2Workspace(field,operator_options=dict(resonance_policy='gdv'))
    small=((0,0,1),(1,1,0))
    large=(*small,(3,0,0),(0,0,0))
    error=float(np.max(abs(workspace.matrix(small)-workspace.matrix(large)[:2,:2])))
    assert error==0.
    report['fixed_operator_support_invariance_error_cm']=error
    small_frame=workspace.lifted_wavefunctions(small,np.eye(len(small)),np.zeros(len(small)))
    large_frame=workspace.lifted_wavefunctions(large,np.eye(len(large)),np.zeros(len(large)))
    keys=set(small_frame)|set(large_frame)
    error=max(float(np.max(abs(small_frame.get(q,np.zeros(len(small)))-
        large_frame.get(q,np.zeros(len(large)))[:len(small)]))) for q in keys)
    assert error==0.
    report['contact_frame_support_invariance_error']=error
    # A decoupled spectator translates the full interaction path exactly.
    f3=np.zeros((4,)*3)
    f3[:3,:3,:3]=cubic
    spectator_field=modal_field([*w,2190.],f3)
    workspace=CanonicalGVPT2Workspace(spectator_field,operator_options=dict(resonance_policy='gdv'))
    cold=tuple((*state,0) for state in large)
    hot=tuple((*state,1) for state in large)
    error=float(np.max(abs(workspace.matrix(hot)-workspace.matrix(cold)-2190.*np.eye(len(cold)))))
    assert error<1e-10
    report['decoupled_spectator_operator_error_cm']=error
    from matrix_trinity.gvpt2_rates import gvpt2_rate_reference
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
    field=modal_field([500.,1005.],constant=7.)
    pairs=np.array([(baseline.states.index((1,0)),baseline.states.index((0,0))),
                    (baseline.states.index((0,1)),baseline.states.index((0,0)))])
    dipole=SonicPropertyDerivatives(np.array([[1.,0.],[0.,.5],[0.,0.]]),np.zeros((3,2,2)),np.zeros((3,2,2,2)))
    rates0=gvpt2_rate_reference(baseline,field,dipole,pairs,coordinate_id='harmonic-qualification',allowed=np.ones(2,bool))
    rates1=gvpt2_rate_reference(fixed,field,dipole,pairs,coordinate_id='harmonic-qualification',allowed=np.ones(2,bool))
    report['public_property_rate_relative_error']=float(np.max(abs(rates0.rates_s_inverse-rates1.rates_s_inverse)/rates0.rates_s_inverse))
    assert report['public_property_rate_relative_error']<1e-12
    with tempfile.TemporaryDirectory() as directory:
        options=dict(controls,checkpoint_path=Path(directory)/'complex_warm.json',
                     initial_tracked_states=solved['tracked_states'])
        warm=refine_targeted_polyads([{(i,) for i in range(6)}],inputs[1],build,external,**options)
        resumed=refine_targeted_polyads([{(i,) for i in range(6)}],inputs[1],build,external,**options)
        assert warm['converged'] and resumed['resumed']
        error=max(abs(a['energy_cm']-b['energy_cm']) for a,b in zip(warm['tracked_states'],resumed['tracked_states']))
        assert error==0.
        report['complex_warm_checkpoint_resume_error_cm']=error
    report['schema']='matrix.trinity.production-targeted-polyad-qualification.v1'
    report['implementation_sha256']=hashlib.sha256((CODE/'packages/matrix-trinity/src/matrix_trinity/targeted_polyads.py').read_bytes()).hexdigest()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
