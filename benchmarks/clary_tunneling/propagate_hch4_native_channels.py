"""Propagate a finite J=0 native Galerkin operator on the unchanged CBE PES.

This is an explicit finite-basis propagation, not complete molecular k(T).
It retains the ten native complementary directions, the primary stretch and
the full rovibrational measure. Excited-basis, quadrature and asymptotic
qualification are mandatory before any molecular rate may be emitted.
"""
import argparse
import hashlib
import json
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtri,logsumexp
from scipy.stats import qmc
from qualify_hch4_native_chart import prepare,active_coordinates
from qualify_pas_hch4 import ARCHIVE,REPORT,KANG,serial
from hch4_primary_surface import DIRECTORY,MASSES
from matrix_trinity.native_active_bath import NativeActiveBathChart
from matrix_kinetics.native_channel_projection import project_native_channels
from matrix_kinetics.coupled_channels import coupled_block_transmission
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm


def basis_setup(source,model,quadrature_power,seed):
    row=np.load(REPORT/'complete_hch4_fields/node_+0.000000000.npz')
    xyz=row['xyz'];a=active_coordinates(source,xyz)
    centered=xyz-np.average(xyz,axis=0,weights=MASSES)
    canonical=model.geometry(np.r_[a,np.zeros(10)])
    u,_,vh=np.linalg.svd(centered.T @ (MASSES[:,None]*canonical));rotation=u@vh
    archive=np.load(ARCHIVE);frequencies=archive['internal_0_frequencies']
    modes=np.einsum('iaj,ab->ibj',archive['internal_0_vectors'].reshape(6,3,12),rotation).reshape(18,12)
    hessian=modes @ np.diag(frequencies*abs(frequencies)/KANG) @ modes.T
    values,axes=np.linalg.eigh(model.reference_bath.T @ hessian @ model.reference_bath)
    if min(values)<=0:raise ValueError('reference complementary harmonic field is not stable')
    model=NativeActiveBathChart(model.definition,model.masses,model.active_geometry,
        model.reference_bath @ axes,active_dimension=2,energy_gradient=model.energy_gradient,
        bath_gauge='reference_projected',chart_tolerance=1e-13)
    jac=model.jacobian(np.r_[a,np.zeros(10)])
    tangent=jac[:,1]*np.repeat(np.sqrt(MASSES),3)
    force=float(tangent @ hessian @ tangent)
    g=model.rovibrational_metric(np.r_[a,np.zeros(10)])[1,1]/.529177210903**2
    if force<=0:raise ValueError('primary stretch reference force is nonpositive')
    widths=np.r_[(KANG*g/force)**.25,np.sqrt(KANG/np.sqrt(values*KANG))]
    rows=json.loads((REPORT/'hch4_smith_variational_path.json').read_text())['points']
    coordinates=np.array([active_coordinates(source,np.array(r['xyz_A'])) for r in rows])
    order=np.argsort(coordinates[:,0]);coordinates=coordinates[order]
    if np.any(np.diff(coordinates[:,0])<=0):raise ValueError('backbone active coordinate is not ordered')
    # These geometric asymptotes are already fixed by the frozen source model.
    product=np.asarray(json.loads((REPORT/'hch4_cvt_sct_rates.json').read_text())['fragment_thresholds']['product_geometry_A'])
    reactant=np.asarray(json.loads((REPORT.parent.parent/'papers/figures/sct_sctst/molecular_figure_provenance.json').read_text())['methane_minimum_xyz_A'])
    left=2*np.linalg.norm(product[5]-product[0])-.7
    right=2*np.linalg.norm(reactant[0]-reactant[1])-.7
    curve=PchipInterpolator(np.r_[-100.,-24.,coordinates[:,0],24.,100.],
        np.r_[left,left,coordinates[:,1],right,right],extrapolate=False)
    sample=qmc.Sobol(11,scramble=True,seed=seed).random_base2(quadrature_power-1)
    sample=np.vstack([sample,1-sample])
    y=ndtri(np.clip(sample,1e-12,1-1e-12))/np.sqrt(2)
    # Divide both basis and derivative values by sqrt of the sampling density.
    # This is importance quadrature of the same Hermite functions, not a
    # derivative of the polynomial ratio. All quadrature weights are positive.
    f=np.column_stack([np.ones(len(y)),np.sqrt(2)*y])
    derivative=np.zeros((len(y),14,12))
    derivative[:,:11]=-y[:,:,None]*f[:,None,:]
    for i in range(11):derivative[:,i,i+1]+=np.sqrt(2)
    return model,widths,curve,y,f,derivative


def run(power=5,seed=741022,ds=.08,de=50.):
    started=time.monotonic();source,initial,counter=prepare()
    model,widths,curve,y,f,derivatives=basis_setup(source,initial,power,seed)
    coarse=np.unique(np.r_[-36.,-28.,-24.,-20.,-16.,-12.,-8.,-6.,-5.,-4.,-3.,-2.5,
        np.linspace(-2.,2.,21),2.5,3.,4.,5.,6.,8.,12.,16.,20.,24.,28.,36.])
    name=f'native_J0_n12_q{len(y)}_seed{seed}'
    plan=dict(scope='finite coupled native propagation; no complete molecular rate',
        quadrature='positive antithetic scrambled Sobol Gaussian importance rule',
        quadrature_points=len(y),seed=seed,reactive_coefficient_nodes_A=coarse,
        source_PES_sha256=source.geometry_control['CBE_source_sha256'],
        source_archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        transverse_basis='native GIC Hermite vacuum plus all eleven single excitations',
        integration_map='physical_cartesian_pullback_with_forward_GIC_quantum_basis',
        bath_gauge='reference_projected',coordinate_scales=widths,J=0,
        full_native_potential_and_kinetic_couplings_retained_in_supplied_basis=True,
        new_electronic_calculations=0,complete_molecular_rate_qualified=False)
    plan_json=json.dumps(serial(plan),sort_keys=True)
    (DIRECTORY/(name+'_plan.json')).write_text(plan_json+'\n')
    cache=DIRECTORY/(name+'_coefficients.npz')
    if cache.exists():
        stored=np.load(cache)
        if str(stored['plan_sha256'])!=hashlib.sha256(plan_json.encode()).hexdigest():
            raise ValueError('native quadrature cache differs from the declared plan')
        potential=stored['potential'];metric=stored['metric'];volume=stored['volume']
        basis_table=stored['basis'];derivative_table=stored['derivatives']
    else:
        potential=np.empty((len(coarse),len(y)));metric=np.empty((len(coarse),len(y),15,15))
        volume=np.empty_like(potential)
        basis_table=np.empty((len(coarse),len(y),12));derivative_table=np.zeros((len(coarse),len(y),14,12))
        for i,s in enumerate(coarse):
            transform=np.eye(15);transform[1:12,1:12]=np.diag(widths);transform[1,0]=curve(s,1)
            inverse=np.linalg.inv(transform);logjac=np.log(widths).sum()
            for m,point in enumerate(y):
                coordinates=np.r_[s,curve(s)+widths[0]*point[0],widths[1:]*point[1:]]
                c=model.quadrature_coefficients(coordinates)
                potential[i,m]=c['potential']
                metric[i,m]=inverse @ c['contravariant_rovibrational_metric'] @ inverse.T
                volume[i,m]=c['log_volume_weight']+logjac
                xyz=c['cartesian_geometry_angstrom']
                native,dnative=model.native_basis_coordinates(xyz,[s,curve(s)])
                xi=native[1:]/widths
                chain=(dnative[1:] @ c['cartesian_jacobian_angstrom'][:,1:])
                chain=chain/widths[:,None]*widths[None,:]
                amplitude=np.exp(.5*(point@point-xi@xi))
                value=np.r_[1.,np.sqrt(2)*xi]
                slope=-xi[:,None]*value[None,:]
                slope[:,1:]+=np.sqrt(2)*np.eye(11)
                basis_table[i,m]=amplitude*value
                derivative_table[i,m,:11]=amplitude*chain.T @ slope
            if i%8==0:print('coefficients',i+1,'/',len(coarse),'seconds',round(time.monotonic()-started,1),flush=True)
        np.savez_compressed(cache,potential=potential,metric=metric,volume=volume,
            basis=basis_table,derivatives=derivative_table,
            plan_sha256=hashlib.sha256(plan_json.encode()).hexdigest())
    # Convex interpolation preserves positivity of the entire metric. This is
    # a numerical coefficient interpolation of the original global fitted PES,
    # never a new electronic acquisition. Its refinement remains a separate gate.
    grid=np.linspace(-36.,36.,round(72/ds)+1)
    def interpolate(table):
        flat=table.reshape(len(coarse),-1)
        return np.column_stack([np.interp(grid,coarse,column) for column in flat.T]).reshape((len(grid),)+table.shape[1:])
    operator=project_native_channels(grid,np.full(len(y),1/len(y)),interpolate(basis_table),interpolate(derivative_table),
        interpolate(potential),interpolate(metric),interpolate(volume),
        kinetic_prefactor_cm=kinetic_scale_cm()/2)
    condition=operator.pop('maximum_overlap_condition')
    for key in ['overlap_normalizer','full_curved_measure_retained','mixed_metric_terms_retained']:operator.pop(key)
    energy=np.arange(9000.+de/2,20000.,de)
    propagated=coupled_block_transmission(energies_cm=energy,**operator)
    temperatures=np.array([250.,300.]);beta=1.438776877/temperatures
    origin=json.loads((DIRECTORY/'bound_reactant_hdc_inputs.json').read_text())['records'][-1]['zero_point_cm']
    with np.errstate(divide='ignore'):
        logweight=np.log(propagated['cumulative_reaction_probability'])[None,:]-beta[:,None]*(energy-origin)
        logweight[:,[0,-1]]+=np.log(.5)
    integrals=np.exp(logsumexp(logweight,axis=1)+np.log(de))
    lead_reference=[]
    for side in ['left','right']:
        lead=operator[side+'_periodic_lead'];b=lead['outgoing_hopping_cm']
        lead_reference.append(np.linalg.eigvalsh(lead['onsite_cm']+b+b.conj().T).tolist())
    result=dict(plan=plan,maximum_overlap_condition=condition,
        maximum_flux_error=propagated['maximum_flux_error'],temperatures_K=temperatures,
        finite_J0_thermal_flux_integrals_cm=integrals,
        definition='integral N_finite_J0(E) exp[-beta(E-reactant_PT_ZPE)] dE; not bimolecular k(T)',
        endpoint_Bloch_k_zero_energies_cm=lead_reference,
        analytic_PES_evaluations_in_this_run=counter[0],elapsed_seconds=time.monotonic()-started,
        excited_basis_convergence_tested=False,quadrature_convergence_tested=False,
        coefficient_interpolation_convergence_tested=False,asymptotic_spectra_qualified=False,
        rotational_J_sum_completed=False,complete_molecular_rate_qualified=False)
    np.savez_compressed(DIRECTORY/(name+'_propagation.npz'),energy_cm=energy,
        cumulative_reaction_probability=propagated['cumulative_reaction_probability'],
        incoming_transmission=propagated['incoming_transmission'])
    (DIRECTORY/(name+'_result.json')).write_text(json.dumps(serial(result),indent=2)+'\n')
    print(json.dumps(serial(result),indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--quadrature-power',type=int,default=5)
    parser.add_argument('--seed',type=int,default=741022);parser.add_argument('--ds',type=float,default=.08)
    parser.add_argument('--de',type=float,default=50.)
    args=parser.parse_args();run(args.quadrature_power,args.seed,args.ds,args.de)
