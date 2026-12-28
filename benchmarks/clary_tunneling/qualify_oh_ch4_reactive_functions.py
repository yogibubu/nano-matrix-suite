"""Finite functional-form qualification on archived OH+CH4 Hessians only."""
import json,socket,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from fit_oh_ch4_path_hessian_derivatives import ROOT,BASE,SOURCE,OUT,CASE,load_transport_samples
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.native_reactive_response import NativeReactiveResponseBasis,harmonic_response_scales
from matrix_architect.reactive_bond_order import ReactiveBondOrderFunctions,BondOrderJet
from matrix_architect.reaction_path_hessian_fit import fit_native_hessian_response,transverse_kernel_spectrum
from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
from matrix_chem import BOHR_TO_ANGSTROM

CALIBRATION=(-.5,-.15,-.05,0.,.15,.5)
CONFIGURATIONS=(('periodic_native','none','column'),
                ('periodic_native_physical','none','harmonic'),
                ('valence_periodic_physical','valence','harmonic'))


def support_function(atlas,reference):
    distances=[np.linalg.norm(reference[0]-reference[j]) for j in (1,5)]
    functional=ReactiveBondOrderFunctions(7,(0,1),(0,5),distances,(4.,4.))
    graph={(0,1),(1,2),(1,3),(1,4),(0,5),(5,6)}
    kernel=NativeCorrectionHessianDesign(atlas.primitives,atlas.field,[])
    kinds={}
    for i in range(len(atlas.primitives)):
        bonds=[tuple(sorted(atlas.primitives[b].atoms)) for b in kernel.supports[i]]
        roles=set()
        for bond in bonds:
            if bond==(0,1):roles.add(0)
            elif bond==(0,5):roles.add(1)
            elif bond not in graph:roles.update((0,1))
        kinds[i]=roles
    cache={}
    def evaluate(index,xyz):
        key=np.asarray(xyz).tobytes()
        if key not in cache:
            cache.clear();cache[key]=(functional.occupancy(xyz,0),functional.occupancy(xyz,1),functional.overlap(xyz))
        jets=cache[key];roles=kinds[index]
        if len(roles)==2:return jets[2]
        if roles:return jets[next(iter(roles))]
        return BondOrderJet(1.,np.zeros(xyz.size),np.zeros((xyz.size,xyz.size)))
    return evaluate,kinds


def run():
    host=socket.gethostname()
    if host not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    folder=OUT/'functional_qualification';folder.mkdir(parents=True,exist_ok=True)
    plan=dict(case=CASE,calibration_positions=list(CALIBRATION),configuration_order=[list(c) for c in CONFIGURATIONS],
        transverse_frequency_tolerance_cm=10.,harmonic_ZPE_tolerance_cm=10.,
        Hessian_calibration_element_tolerance_cm=10.,negative_transverse_eigenvalues='reject; never clip',
        source_PES_calls=0,fit_off_TS_cubic_quartic=False,acquire_new_IRC_or_DVR=False,
        derivative_scope='dH/ds and d2H/ds2 in the declared transported transverse chart',
        complete_global_PES_and_rates='not established by a quadratic-kernel qualification',
        model_derivative_error_assessment='Hessian change over 0.01 angstrom sqrt(amu), tolerance 10 cm^-1')
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    atlaspath=ROOT/'docs/reports/oh_ch4_joint_native_20261026/parent-native-v2.json'
    atlas=load_native_pic_field(atlaspath);answers=[]
    for transport in ('direct','parallel'):
        raw,samples=load_transport_samples(transport);frequencies=raw['frequencies_cm'][2:]
        for sample in samples:
            if sample['arc']==0.:sample['xyz']=raw['xyz']
        metric_checks=[]
        for sample in samples:
            inverse=np.linalg.inv(sample['coordinate_transform'])
            actual=inverse@sample['source_metric']@inverse.T*HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
            error=float(np.max(abs(actual-np.diag(frequencies))))
            if error>1e-6:raise ValueError('archived kinetic metric inconsistent with common transverse coordinates')
            metric_checks.append(dict(arc=sample['arc'],maximum_metric_residual_cm=error))
        reference=raw['xyz'];positions=np.array([r['arc'] for r in samples])
        selection=np.array([i for i,r in enumerate(samples) if r['arc'] in CALIBRATION])
        tsindex=list(positions[selection]).index(0.)
        hessians=np.array([r['hessian'] for r in samples])
        support,kinds=support_function(atlas,reference)
        for name,window,normalization in CONFIGURATIONS:
            basis=NativeReactiveResponseBasis(atlas,reference,support=support if window=='valence' else None)
            values=np.array([basis.design(r['xyz'])[0] for r in samples])
            # The archived textual path geometry is rounded: enforce the full-precision TS reference.
            values[list(positions).index(0.)]=0.
            physical=None
            if normalization=='harmonic':
                mass=np.array([1.00782503223,12.,1.00782503223,1.00782503223,1.00782503223,15.99491461957,1.00782503223])
                kang=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE*BOHR_TO_ANGSTROM**2
                l=raw['vectors'][:,1:]/np.repeat(np.sqrt(mass),3)[:,None]*np.sqrt(kang/raw['frequencies_cm'][1:])[None,:]
                _,g,h=basis.design(reference);g/=BOHR_TO_ANGSTROM;h/=BOHR_TO_ANGSTROM**2
                first=l.T@g;second=np.einsum('ia,ijt,jb->abt',l,h,l,optimize=True)
                physical=harmonic_response_scales(first,second)
            active=np.linalg.norm(values[selection],axis=0)>1e-10
            if physical is not None:active&=physical>1e-10
            fit=fit_native_hessian_response(values[selection][:,active],hessians[selection],reference_index=tsindex,
                tolerance=10.,basis_labels=[s for s,a in zip(basis.labels,active) if a],hessian_unit='cm^-1 per TS normal-coordinate product',
                normalization_scales=physical[active] if physical is not None else None)
            rows=[]
            for i,r in enumerate(samples):
                predicted=fit.evaluate(values[i,active]);observed=r['hessian']
                model_eigen,min_eigen=transverse_kernel_spectrum(predicted,frequencies);ref_eigen,min_ref=transverse_kernel_spectrum(observed,frequencies)
                stable=model_eigen is not None and ref_eigen is not None
                zpe=float(.5*sum(model_eigen-ref_eigen)) if stable else None
                maximum=float(max(abs(model_eigen-ref_eigen))) if stable else None
                passed=stable and abs(zpe)<=10. and maximum<=10.
                rows.append(dict(arc=r['arc'],calibration=i in selection,transverse_stable=stable,
                    minimum_model_squared_frequency_cm2=min_eigen,minimum_reference_squared_frequency_cm2=min_ref,
                    harmonic_ZPE_error_cm=zpe,maximum_frequency_error_cm=maximum,
                    maximum_Hessian_element_error_cm=float(np.max(abs(predicted-observed))),passed=bool(passed)))
            # Model-only numerical check of path differentiation; no electronic/Hessian data added.
            geometry=CubicSpline(positions,np.array([r['xyz'] for r in samples]),axis=0)
            derivative=[]
            for s in (-.1,0.,.1):
                x=geometry(s);v=geometry(s,1).reshape(-1);a=geometry(s,2).reshape(-1)
                value,g,h=basis.design(x);g/=BOHR_TO_ANGSTROM;h/=BOHR_TO_ANGSTROM**2
                first=v@g;second=np.einsum('i,ijt,j->t',v,h,v,optimize=True)+a@g
                c=fit.evaluate(first[active],1);q=fit.evaluate(second[active],2)
                checks=[]
                for step in (2e-4,1e-4):
                    fm=fit.evaluate(basis.design(geometry(s-step))[0][active]);fp=fit.evaluate(basis.design(geometry(s+step))[0][active]);f0=fit.evaluate(value[active])
                    first_error=float(np.max(abs(c-(fp-fm)/(2*step))))
                    second_error=float(np.max(abs(q-(fp-2*f0+fm)/step**2)))
                    checks.append(dict(step=step,first_max_difference=first_error,second_max_difference=second_error,
                        first_Hessian_change_error_cm=first_error*.01,second_Hessian_change_error_cm=second_error*.01**2/2))
                derivative.append(dict(arc=s,checks=checks,assessment_displacement_A_sqrt_amu=.01,
                    passed=checks[-1]['first_Hessian_change_error_cm']<=10. and checks[-1]['second_Hessian_change_error_cm']<=10.))
            withheld=[r for r in rows if not r['calibration']]
            item=dict(configuration=name,transport=transport,fit=fit.report,rows=rows,derivative_checks=derivative,kinetic_metric_checks=metric_checks,
                withheld_kernel_qualified=all(r['passed'] for r in withheld),
                model_derivative_checks_passed=all(r['passed'] for r in derivative),
                complete_global_PES_qualified=False,anharmonic_rates_qualified=False)
            answers.append(item)
            np.savez_compressed(folder/f'{name}_{transport}.npz',coefficients=fit.coefficients,active=active,reference_hessian=fit.reference_hessian)
            print('FUNCTIONAL_QUALIFICATION',name,transport,[(r['arc'],r['harmonic_ZPE_error_cm'],r['maximum_frequency_error_cm'],r['passed']) for r in withheld],flush=True)
            (folder/'results.json').write_text(json.dumps(dict(plan=plan,host=host,input_atlas_sha256=hashlib.sha256(atlaspath.read_bytes()).hexdigest(),
                results=answers,completed=len(answers)==len(CONFIGURATIONS)*2),indent=2)+'\n')
    inputs=[atlaspath,BASE/CASE/'owner_aligned_fields/TS_field.npz',SOURCE/CASE/'path.json']
    inputs.extend(BASE/CASE/'owner_aligned_fields'/f"node_{r['arc']:+.9f}.npz" for r in samples)
    codes=[Path(__file__),ROOT/'packages/matrix-architect/src/matrix_architect/native_reactive_response.py',
        ROOT/'packages/matrix-architect/src/matrix_architect/reaction_path_hessian_fit.py',
        ROOT/'benchmarks/clary_tunneling/fit_oh_ch4_path_hessian_derivatives.py']
    accepted=[name for name,_,_ in CONFIGURATIONS if all(r['withheld_kernel_qualified'] and r['model_derivative_checks_passed']
        for r in answers if r['configuration']==name)]
    summary=dict(plan=plan,host=host,results=answers,completed=True,
        accepted_kernel_configurations=accepted,complete_global_PES_qualified=False,
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in codes})
    (folder/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    decision=dict(status='no tested functional form qualifies on the complete acquired domain' if not accepted else 'kernel candidates passed',
        accepted_kernel_configurations=accepted,complete_global_PES_qualified=False,anharmonic_rates_qualified=False,
        no_new_PES_or_electronic_points=True,source_high_derivatives_used_for_fitting=False)
    (folder/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    return answers

if __name__=='__main__':run()
