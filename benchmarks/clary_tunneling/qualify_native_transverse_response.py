"""Native Hessian response: five source anchors, protected scalar path correction.

No withheld anharmonic field or rate selects the response. Only resident
model evaluations supply the intermediate residual coefficient values.
"""
from pathlib import Path
import json,socket,shutil
import numpy as np
import qualify_native_rigid_invariance as baseline
import qualify_oh_ch4_local_native_rates as comparison
from matrix_architect.eckart_invariant_field import EckartInvariantKernel
from matrix_architect.native_transverse_completion import C4CartesianPath,TransverseNativeDisplacement
from matrix_architect.irc_hessian_refinement import IRCChartJet,ProtectedIRCCurve,IRCTransverseRefinedZAFF
from matrix_architect.reaction_path_hessian_fit import fit_positive_native_hessian_response,blend_positive_native_hessians,rational_positive_native_hessians,gaussian_positive_native_hessians
from matrix_architect.reactive_bond_order import ReactiveBondOrderFunctions
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows


def build(case,*,prepared=None,output_directory=None,local_lam_kernel=None,
          calibration_positions=(-.5,-.15,-.05,0.,.15,.5),response_domain='calibration',
          transport_hessian_jets=False,bounded_log_blend=False,rational_response=False,gaussian_response=False):
    oh=baseline.oh
    if prepared is None:
        owner=baseline.previous.oh if case=='OH_CH4' else baseline.previous.nh
        model,_,raw,source,e0=baseline.build(case)
        refs=json.loads((oh.SOURCE/case/'references.json').read_text());rx=np.array(refs['reactant_embedded_xyz_A'])
    else:model,raw,source,e0,owner,rx=prepared
    mass=owner.MASS;roots=np.repeat(np.sqrt(mass),3)
    folder=(oh.ROOT/'docs/reports/native_positive_transverse_response_20261026'/case
            if output_directory is None else Path(output_directory));folder.mkdir(parents=True,exist_ok=True)
    ts=next(f.base for f in model.base.fields if hasattr(f.base,'quartic_model') and f.base.quartic_model is not None)
    alignment=model.progress.alignment;xyzs=[];velocities=[];arcs=[]
    for row in source:
        x,a,_=alignment.differential(np.asarray(row['xyz_A']));xyzs.append(x)
        velocities.append((a@(np.asarray(row['tangent'])/roots)).reshape(x.shape));arcs.append(row['arc_A_sqrt_amu'])
    curve=C4CartesianPath(arcs,xyzs,velocities)
    kernel=EckartInvariantKernel(ts.kernel,raw['xyz'],mass)
    l=raw['vectors']/roots[:,None]*np.sqrt(oh.KANG/abs(raw['frequencies_cm']))[None,:]
    _,j,_=kernel.value(raw['xyz']);inverse=np.linalg.inv((l.T@j).T)
    skip=1+getattr(owner,'TS_LAM_count',int(case=='OH_CH4'))
    projection=inverse[skip:]
    transverse=TransverseNativeDisplacement(kernel,model.progress,curve,projection);m=len(projection)
    lam=(TransverseNativeDisplacement(kernel,model.progress,curve,inverse[1:skip])
         if local_lam_kernel is None else TransverseNativeDisplacement(
             EckartInvariantKernel(local_lam_kernel,raw['xyz'],mass),model.progress,curve,np.eye(skip-1)))
    def chart(xyz):
        p=model.progress(xyz);z,j,h=transverse.value(xyz);b=oh.BOHR_TO_ANGSTROM
        return IRCChartJet(np.r_[p.value,z],np.vstack((p.gradient_per_bohr,j.T*b)),
            np.concatenate((p.hessian_per_bohr2[None],h.transpose(2,0,1)*b*b)))
    def realization(xyz):
        c=chart(xyz);b=oh.BOHR_TO_ANGSTROM
        j=c.jacobian_per_bohr/b;h=c.hessians_per_bohr2/(b*b)
        rigid=eckart_rigid_constraint_rows(xyz,mass)
        _,jl,hl=lam.value(xyz)
        system=np.vstack((j[1:],j[[0]],jl.T,rigid))
        a=np.linalg.solve(system,np.vstack((np.eye(m),np.zeros((7+skip-1,m)))))
        rhs=np.einsum('kij,ia,jb->kab',h,a,a,optimize=True)
        lam_rhs=np.einsum('ijk,ia,jb->kab',hl,a,a,optimize=True)
        rhs=np.concatenate((rhs[1:],rhs[[0]],lam_rhs,np.zeros((6,m,m))))
        second=-np.linalg.solve(system,rhs.reshape(len(system),m*m)).reshape(len(system),m,m)
        return a,second
    def curvature(xyz,energy_gradient_Hessian=None):
        a,b=realization(xyz)
        if energy_gradient_Hessian is None:
            p=model(xyz);g=p.gradient_hartree_per_bohr/oh.BOHR_TO_ANGSTROM
            h=p.hessian_hartree_per_bohr2/oh.BOHR_TO_ANGSTROM**2
        else:g,h=energy_gradient_Hessian
        return a.T@h@a+np.einsum('i,iab->ab',g,b)
    px=model.base.fields[-1].alignment.reference
    pairs=[tuple(i-1 for i in p.atoms) for p in ts.kernel.definition.primitives if p.function=='R']
    ratios=np.array([np.linalg.norm(px[i]-px[j])/np.linalg.norm(rx[i]-rx[j]) for i,j in pairs])
    breaking=pairs[int(np.argmax(ratios))];forming=pairs[int(np.argmin(ratios))]
    lengths=[np.linalg.norm(raw['xyz'][i]-raw['xyz'][j]) for i,j in (breaking,forming)]
    support=ReactiveBondOrderFunctions(len(mass),breaking,forming,lengths,(4.,4.))
    u0=support.progress(raw['xyz']).value
    calibration=tuple(map(float,calibration_positions))
    if len(calibration)!=6 or calibration[3]!=0. or np.any(np.diff(calibration)<=0):
        raise ValueError('five ordered off-TS centers and a TS at index three required')
    values=[];observations=[];centers=[]
    for arc in calibration:
        packet=dict(np.load(owner.FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'));xyz=packet['xyz']
        u=support.progress(xyz).value-u0;values.append([u**k for k in range(1,6)]);centers.append(xyz)
        observations.append(curvature(xyz,(packet['gradient'],packet['hessian'])))
    if sum(map(bool,(bounded_log_blend,rational_response,gaussian_response)))>1:raise ValueError('one response functional form required')
    if gaussian_response:
        fit=gaussian_positive_native_hessians([row[0] for row in values],observations,reference_index=3)
    elif rational_response:
        fit=rational_positive_native_hessians([row[0] for row in values],observations,reference_index=3)
    elif bounded_log_blend:
        fit=blend_positive_native_hessians([row[0] for row in values],observations,reference_index=3)
    else:
        fit=fit_positive_native_hessian_response(values,observations,reference_index=3,tolerance=10./oh.CM_PER_HARTREE,
            basis_labels=[f'bounded_inverse_fourth_exchange^{k}' for k in range(1,6)],
            hessian_unit='hartree per transverse TS oscillator coordinate product')
    saved=dict(reference_half=fit.reference_half,response_schema=np.array(fit.report['schema']))
    if hasattr(fit,'coefficients'):
        saved['coefficients']=fit.coefficients
        if hasattr(fit,'width'):saved.update(native_positions=fit.positions,width=fit.width)
    else:saved.update(native_positions=fit.positions,logarithms=fit.logarithms)
    if hasattr(fit,'barycentric_weights'):saved['barycentric_weights']=fit.barycentric_weights
    np.savez_compressed(folder/'native_response_function.npz',**saved)
    np.savez_compressed(folder/'native_kernel_observations.npz',positions=np.array(calibration),
        geometries=np.array(centers),kernels=np.array(observations),masses=mass,symbols=np.array(ts.atoms),
        sam_modes=np.arange(skip,len(raw['frequencies_cm'])),lam_modes=np.arange(1,skip))
    if response_domain not in ('calibration','native_channel'):raise ValueError('declared response domain required')
    selected=([i for i,s in enumerate(arcs) if calibration[0]<=s<=calibration[-1]]
              if response_domain=='calibration' else list(range(len(arcs))))
    s=np.array(arcs)[selected];delta=[]
    protected=[];audit=[]
    for i,index in enumerate(selected):
        xyz=np.array(source[index]['xyz_A']);arc=arcs[index]
        u=support.progress(xyz).value-u0
        observed_u=[support.progress(x).value-u0 for x in centers]
        edge=np.clip(u,min(observed_u),max(observed_u))
        # Outside the observed interval continue log(K) with its boundary
        # slope. The native variable is bounded; no high-degree polynomial
        # extrapolation or reference rate determines this continuation.
        design=([u**k for k in range(1,6)] if response_domain=='calibration' else
                [edge**k+k*edge**(k-1)*(u-edge) for k in range(1,6)])
        target=fit.evaluate_position(u) if bounded_log_blend or rational_response or gaussian_response else fit.evaluate(design)
        residual=target-curvature(xyz)
        if response_domain=='native_channel':
            edge_arc=np.clip(arc,calibration[0],calibration[-1])
            if arc!=edge_arc:
                endpoint=s[0] if arc<edge_arc else s[-1]
                t=(arc-edge_arc)/(endpoint-edge_arc)
                residual*=1-(126*t**5-420*t**6+540*t**7-315*t**8+70*t**9)
        if (any(abs(arc-a)<1e-9 for a in calibration)
                or i in (0,len(selected)-1)):
            residual[:]=0.
            # Off-stationary anchors measure E/G/H, not C3/Q4. Preserve
            # their kernel value while allowing the fitted IRC response to
            # supply its first/second derivatives. Only TS/endpoints carry
            # independently measured stationary fourth-order constraints.
            if not transport_hessian_jets or abs(arc)<1e-9 or i in (0,len(selected)-1):protected.append(i)
        weight=support.overlap(xyz).value
        if weight<=1e-12:raise ValueError('native bond support missing inside the calibrated channel')
        delta.append(residual/weight)
        audit.append(dict(arc=arc,maximum_coefficient_change_cm=float(np.max(abs(residual)))*oh.CM_PER_HARTREE))
    np.savez_compressed(folder/'native_scalar_response.npz',arc_positions=s,quadratic_residual=np.array(delta),
        protected_indices=np.array(protected),projection=projection,reference_progress=u0,reference_bond_lengths=lengths)
    quadratic=ProtectedIRCCurve(s,np.array(delta),protected_indices=protected)
    linear=ProtectedIRCCurve(s,np.zeros((len(s),m)),protected_indices=protected)
    fitted=IRCTransverseRefinedZAFF(model,chart,linear,quadratic,support.overlap,transverse_radius=1.)
    invariant=[]
    for row in source:
        xyz=np.array(row['xyz_A']);a=model(xyz);b=fitted(xyz)
        invariant.append(dict(arc=row['arc_A_sqrt_amu'],energy_change_cm=float((b.energy_hartree-a.energy_hartree)*oh.CM_PER_HARTREE),
            gradient_change=float(np.max(abs(b.gradient_hartree_per_bohr-a.gradient_hartree_per_bohr))),
            Hessian_change=float(np.max(abs(b.hessian_hartree_per_bohr2-a.hessian_hartree_per_bohr2)))))
    if max(abs(r['energy_change_cm']) for r in invariant)>1e-5 or max(r['gradient_change'] for r in invariant)>1e-7:
        raise ValueError('resident IRC energy or gradient changed')
    if any(r['Hessian_change']>1e-7 for r in invariant if r['arc'] in calibration):
        raise ValueError('acquired Hessian changed')
    (folder/'plan.json').write_text(json.dumps(dict(case=case,source_Hessians=5,new_source_observations=0,
        rate_parameters_changed=False,fit=fit.report,breaking_bond=breaking,forming_bond=forming,
        response_domain=response_domain,transport_hessian_jets=transport_hessian_jets,bounded_log_blend=bounded_log_blend,rational_response=rational_response,gaussian_response=gaussian_response,
        source_IRC_invariance=invariant,coefficient_changes=audit,
        approximation='five-anchor native quadratic response; purely transverse higher derivatives not observed'),indent=2)+'\n')
    return fitted,model,raw,owner,folder,source


def configure(case,owner,folder):
    oh=baseline.oh
    old=oh.ROOT/'docs/reports/native_rigid_invariance_20261026'/case/'original_PES_complete_rates.json'
    shutil.copy2(old,folder/old.name)
    comparison.CASE=case;comparison.MASS=owner.MASS;comparison.FOLDER=folder
    comparison.identity_extra_files=[Path(__file__).resolve(),Path(baseline.__file__).resolve(),
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/eckart_invariant_field.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/reaction_path_hessian_fit.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/irc_hessian_refinement.py',
        oh.ROOT/'packages/matrix-architect/src/matrix_architect/native_transverse_completion.py']


def run(case):
    fitted,_,raw,owner,folder,_=build(case);configure(case,owner,folder)
    report=comparison.acquire_fields(fitted,raw)
    if report['failed']:
        print('TRANSVERSE_RESPONSE_REJECTED',case,report['failed'],flush=True);return
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
