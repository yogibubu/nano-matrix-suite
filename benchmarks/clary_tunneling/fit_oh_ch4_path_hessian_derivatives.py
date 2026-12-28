"""Infer reaction-index derivatives from six archived transported Hessians."""
import sys,json,socket
from pathlib import Path
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.interpolate import CubicSpline
from matrix_architect.reaction_path_hessian_fit import fit_native_hessian_response,transverse_kernel_spectrum
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'docs/reports/reference_sctst_sct_lam_20261025'
SOURCE=ROOT/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025'
OUT=ROOT/'docs/reports/oh_ch4_valence_calibration_20261026'
CASE='OH_CH4'
CM_PER_HARTREE=219474.6313632


def load_transport_samples(transport):
    raw=dict(np.load(BASE/CASE/'owner_aligned_fields/TS_field.npz'))
    reference_vectors=raw['vectors'][:,2:];reference_frequency=raw['frequencies_cm'][2:]
    path=json.loads((SOURCE/CASE/'path.json').read_text());data=path['points']+path['rejected_fields']
    rotations={0.:np.eye(len(reference_frequency))}
    if transport=='parallel':
        for side in (-1,1):
            ordered=sorted([r for r in data if 0<float(r['arc_A_sqrt_amu'])*side<=.5],
                key=lambda r:abs(float(r['arc_A_sqrt_amu'])))
            previous=reference_vectors;rotation=np.eye(len(reference_frequency))
            for row in ordered:
                current=np.asarray(row['vectors'])[:,1:]
                step,_=orthogonal_procrustes(current,previous)
                rotation=step@rotation;rotations[float(row['arc_A_sqrt_amu'])]=rotation
                previous=current
    samples=[]
    for row in sorted(data,key=lambda p:float(p['arc_A_sqrt_amu'])):
        arc=float(row['arc_A_sqrt_amu'])
        if not -.5<=arc<=.5:continue
        packetpath=BASE/CASE/'owner_aligned_fields'/f'node_{arc:+.9f}.npz'
        if not packetpath.exists():continue
        packet=dict(np.load(packetpath))
        if arc==0.:vectors=reference_vectors;frequencies=reference_frequency
        else:vectors=np.array(row['vectors'])[:,1:];frequencies=np.array(row['frequencies_cm'])[1:]
        rotation,_=orthogonal_procrustes(vectors,reference_vectors)
        if transport=='parallel':rotation=rotations[arc]
        transform=np.sqrt(frequencies[:,None]/reference_frequency[None,:])*rotation
        common=transform.T@packet['hessian']@transform*CM_PER_HARTREE
        samples.append(dict(arc=arc,hessian=common,xyz=np.array(row['xyz_A']),rotation=rotation,
            source_metric=packet['G'],coordinate_transform=transform,
            minimum_subspace_overlap=float(np.linalg.svd(vectors.T@reference_vectors,compute_uv=False).min())))
    return raw,samples


def run(family="inverse4", transport="direct"):
    if transport not in ("direct","parallel"):raise ValueError("declared common-frame transport required")
    if family not in ("inverse4","exchange4","exchange6","native_full"):raise ValueError("declared native functional family required")
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified Oracle or Mac Studio required')
    folder=OUT/('path_hessian_derivatives_'+family+'_'+transport);folder.mkdir(parents=True,exist_ok=True)
    raw,samples=load_transport_samples(transport)
    reference_frequency=raw['frequencies_cm'][2:]
    calibration=[r for r in samples if r['arc'] in (-.5,-.15,-.05,0.,.15,.5)]
    if len(calibration)!=6:raise ValueError('all five prescribed IRC Hessians and TS required')
    positions=np.array([r['arc'] for r in calibration]);hessians=np.array([r['hessian'] for r in calibration])
    # Prescribed native inverse powers on BOTH the cleaving and forming bond.
    # These are geometry functions only; withheld Hessians do not select the fit.
    radii=np.array([[np.linalg.norm(r['xyz'][0]-r['xyz'][j]) for j in (1,5)] for r in samples])
    all_positions=np.array([r['arc'] for r in samples]);ts_index=list(all_positions).index(0.)
    ref_r=radii[ts_index];native=(ref_r[None,:]/radii)**4-1.
    design=np.array([native[:,0],native[:,1],native[:,0]**2,native[:,0]*native[:,1],native[:,1]**2]).T
    selected=np.array([list(all_positions).index(s) for s in positions])
    if family=='native_full':
        from matrix_architect.native_pic_field import load_native_pic_field
        from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
        atlas=load_native_pic_field(ROOT/'docs/reports/oh_ch4_joint_native_20261026/parent-native-v2.json')
        kernel=NativeCorrectionHessianDesign(atlas.primitives,atlas.field,[((i,'native',1,1),) for i in range(len(atlas.primitives))])
        for i in kernel.alpha:kernel.alpha[i]=0.
        values=np.array([kernel.value(r['xyz'])[0] for r in samples]);values-=values[ts_index]
        active=np.linalg.norm(values,axis=0)>1e-10
        design=values[:,active];labels=[f'{p.kind}:{p.atoms}' for p,a in zip(atlas.primitives,active) if a]
        native_curve=CubicSpline(all_positions,design,axis=0)
        def functions(s,order):return native_curve(s,nu=order)
    elif family.startswith('exchange'):
        from matrix_architect.reactive_bond_order import ReactiveBondOrderFunctions
        power=int(family[-1])
        functional=ReactiveBondOrderFunctions(7,(0,1),(0,5),ref_r,(power,power))
        progress=np.array([functional.progress(r['xyz']).value for r in samples])
        progress-=progress[ts_index]
        design=np.array([progress**degree for degree in range(1,6)]).T
        labels=[f'bounded_exchange_R^-{power}_power_{degree}' for degree in range(1,6)]
        native_curve=CubicSpline(all_positions,progress,axis=0)
        def functions(s,order):
            u=native_curve(s);v=native_curve(s,1);w=native_curve(s,2)
            if order==0:return np.array([u**k for k in range(1,6)])
            if order==1:return np.array([k*u**(k-1)*v for k in range(1,6)])
            return np.array([k*u**(k-1)*w+(k*(k-1)*u**(k-2)*v*v if k>1 else 0.) for k in range(1,6)])
    else:
        labels=['(Rbreak_TS/Rbreak)^4-1','(Rform_TS/Rform)^4-1','u_break^2','u_break*u_form','u_form^2']
        native_curve=CubicSpline(all_positions,native,axis=0)
        def functions(s,order):
            u=native_curve(s);v=native_curve(s,1);w=native_curve(s,2)
            if order==0:return np.array([u[0],u[1],u[0]**2,u[0]*u[1],u[1]**2])
            if order==1:return np.array([v[0],v[1],2*u[0]*v[0],v[0]*u[1]+u[0]*v[1],2*u[1]*v[1]])
            return np.array([w[0],w[1],2*(v[0]**2+u[0]*w[0]),w[0]*u[1]+2*v[0]*v[1]+u[0]*w[1],2*(v[1]**2+u[1]*w[1])])
    fit=fit_native_hessian_response(design[selected],hessians,reference_index=3,tolerance=10.,
        basis_labels=labels,hessian_unit='cm^-1 per TS dimensionless normal-coordinate product')
    rows=[]
    for row in samples:
        predicted=fit.evaluate(functions(row['arc'],0));error=predicted-row['hessian'];values=np.linalg.eigvalsh(predicted)
        predicted_frequencies,_=transverse_kernel_spectrum(predicted,reference_frequency)
        exact_frequencies,_=transverse_kernel_spectrum(row['hessian'],reference_frequency)
        stable=predicted_frequencies is not None and exact_frequencies is not None
        frequency_error=predicted_frequencies-exact_frequencies if stable else None
        result=dict(arc=row['arc'],calibration=bool(row['arc'] in positions),
            maximum_hessian_error_cm=float(np.max(abs(error))),
            harmonic_zpe_error_cm=float(.5*sum(frequency_error)) if stable else None,
            maximum_frequency_error_cm=float(max(abs(frequency_error))) if stable else None,
            transverse_stable=stable,
            minimum_hessian_eigenvalue_cm=float(values.min()),minimum_subspace_overlap=row['minimum_subspace_overlap'])
        rows.append(result);print('HESSIAN_PATH',result,flush=True)
    np.savez_compressed(folder/'path_derivatives.npz',positions=positions,hessians=np.array([fit.evaluate(functions(s,0)) for s in positions]),
        cubic_ij_reaction=np.array([fit.evaluate(functions(s,1),1) for s in positions]),
        quartic_ij_reaction_reaction=np.array([fit.evaluate(functions(s,2),2) for s in positions]),coefficients=fit.coefficients)
    withheld=[r for r in rows if not r['calibration']]
    report=dict(case=CASE,functional_family=family,transport=transport,execution_host=socket.gethostname(),fit=fit.report,validation=rows,
        withheld_harmonic_zpe_max_error_cm=max((abs(r['harmonic_zpe_error_cm']) for r in withheld if r['transverse_stable']),default=None),
        all_withheld_transverse_stable=all(r['transverse_stable'] for r in withheld),
        frame='linear mass-metric Procrustes '+transport+' transport of local internal transverse charts',
        scope='transported quadratic transverse kernel; not a full global EVB or complete anharmonic rate validation',
        minimum_cubic_quartic_used=False,withheld_derivatives_used=False,new_PES_calls=0)
    (folder/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SUMMARY',report['withheld_harmonic_zpe_max_error_cm'],flush=True)

if __name__=='__main__':run(*sys.argv[1:])
