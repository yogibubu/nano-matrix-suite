"""Compare retained anharmonic FC/HT amplitudes by two independent transfers.

The saved four-dimensional flat-measure states are embedded by a declared
ESALC tangent map and 23 harmonic vacuum spectators. This qualifies selected
transition amplitudes, not the omitted active/bath Hamiltonian couplings or a
complete molecular spectrum. No nuclear solve or electronic point is added.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_smith import build_vibronic_esalc_chart, build_gic_b_matrix, evaluate_gic_values
from matrix_trinity.vibronic_gaussian import (read_gaussian_vibronic_data,
    align_gaussian_vibronic_data, gaussian_force_field_in_esalc)
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.common_quadratic_modes import (joint_quadratic_modes,
    common_quadratic_coefficients, qualify_quadratic_frequency_partition)
from matrix_trinity.gaussian_coordinate_source import (gaussian_vacuum_coordinate_source,
    gaussian_vacuum_operator_coefficients)
from matrix_trinity.hdc_hamiltonian import _shell_basis
from matrix_dvr.modal_overlap import tensor_sine_dvr_harmonic_projection
from matrix_dvr.sine_galerkin import tensor_sine_dvr_quadrature_wavefunctions
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
BOHR=.529177210903


def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def strengths(fc,ht):
    return dict(FC=np.sum(abs(fc)**2,axis=1),HT=np.sum(abs(ht)**2,axis=1),
        interference=2*np.sum((fc.conj()*ht).real,axis=1),FCHT=np.sum(abs(fc+ht)**2,axis=1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff-only',action='store_true',help='Save exact optical models and common-frame audit, preserving completed contractions')
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    out=ROOT/'anharmonic-optical-transfer-v1';out.mkdir(exist_ok=True)
    if (out/'result.json').exists() and not args.handoff_only:
        print('Preserving completed optical transfer',out,flush=True);return
    start=perf_counter()
    native=ROOT/'mode23-refined-v2/four-coordinate-v1'
    meta=json.loads((native/'domain.json').read_text())
    if not json.loads((native/'quadrature-check.json').read_text())['quadrature_check_passed']:
        raise ValueError('Qualified saved nuclear states required')
    states=np.load(native/'domain.npz');vectors=states['eigenvectors']
    chart=np.load(ROOT/'mode23-refined-v2/observations.npz')
    origin=chart['origin_angstrom'];D=chart['transform_angstrom']
    definition=build_vibronic_esalc_chart(ROOT/'planar-chart.xyzin')
    s2_path=Path(json.loads((ROOT/'request.json').read_text())['source'])
    s0_path=Path('/home/enzo/matrix/jobs/20261022-063034-gdv32-4pyrone_S0_B3LYP_631plusGd_opt_vpt2/4pyrone_S0_B3LYP_631plusGd.fchk')
    properties_path=ROOT.with_name('vibronic_4pyrone_S2_TDA_properties_20261028')/'properties.fchk'
    s2=read_gaussian_vibronic_data(s2_path)
    reference=dict(s2,coordinates_bohr=origin/BOHR)
    s0=align_gaussian_vibronic_data(read_gaussian_vibronic_data(s0_path),reference)
    absorption=align_gaussian_vibronic_data(read_gaussian_vibronic_data(properties_path),s0)
    fields=[gaussian_force_field_in_esalc(data,definition)[0] for data in (s0,s2)]
    wi,ti,si,ei=fields[0].modes()
    B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=origin).rows)
    G=((B*BOHR)/np.repeat(s2['masses_amu'],3)[None,:])@(B*BOHR).T
    ev,U=np.linalg.eigh(G);root=(U*np.sqrt(ev))@U.T
    active=B@D
    left,singular,_=np.linalg.svd(np.linalg.solve(root,active),full_matrices=True)
    if min(singular)<1e-6:raise ValueError('Active optical tangent map is rank deficient')
    complement=root@left[:,4:]
    eigen,rotation=np.linalg.eigh(complement.T@fields[1].force_constants_hartree@complement)
    if min(eigen)<=0:raise ValueError('Harmonic spectator subspace is unstable; no repair allowed')
    bath_omega=HESSIAN_EIGENVALUE_TO_CM*np.sqrt(eigen)
    c=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE)
    lengths=np.array([.6,np.sqrt(2),np.sqrt(2),np.sqrt(2)])
    Aq=np.column_stack([active*lengths,complement@rotation*c/np.sqrt(bath_omega)[None,:]])
    parent=read_gaussian_fchk(s2_path).harmonic_frequencies_cm
    omega=np.r_[parent[[0,3,7,22]],bath_omega]
    tf=Aq*np.sqrt(omega)[None,:]
    sf=evaluate_gic_values(definition,coordinates_angstrom=origin)
    J=np.linalg.solve(tf,ti);shift=np.sqrt(omega)*np.linalg.solve(tf,si-sf)
    gap=(s2['energy_hartree']-s0['energy_hartree']-ei)*CM_PER_HARTREE
    # Diagnose the quadratic Hamiltonian couplings omitted by this wavefunction
    # product embedding. Their smallness is NOT assumed from overlap agreement.
    inverse=np.linalg.inv(Aq)
    F=Aq.T@fields[1].force_constants_hartree@Aq*CM_PER_HARTREE
    kinetic=c*c*(inverse@fields[1].metric_inverse_amu@inverse.T)
    coupling=dict(maximum_active_bath_potential_cm=float(abs(F[:4,4:]).max()),
        maximum_active_bath_kinetic_cm=float(abs(kinetic[:4,4:]).max()),
        potential_frobenius_cm=float(np.linalg.norm(F[:4,4:])),
        scope='diagnostic of omitted Hamiltonian terms, not a perturbative qualification')
    np.savez_compressed(out/'embedding.npz',esalc_from_reference_q=Aq,active_lengths=lengths,
        auxiliary_reference_frequencies_cm=omega,source_frequencies_cm=wi,mode_map=J,
        final_shift_dimensionless=shift,active_bath_potential_cm=F[:4,4:],
        active_bath_kinetic_cm=kinetic[:4,4:])
    counts=tuple(meta['basis_counts']);widths=np.diff(np.array(meta['bounds']),axis=1)[:,0]
    maximum=24
    projected=None
    if not args.handoff_only:
        projected=tensor_sine_dvr_harmonic_projection(vectors,basis_counts=counts,widths=widths,
            maximum_degrees=(maximum,)*4,oscillator_lengths=lengths,quadrature_counts=(192,)*4)
        tensor=projected['coefficients']
    source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (s0_path,s2_path,properties_path,native/'domain.npz',ROOT/'planar-chart.xyzin')}
    report=dict(host=socket.getfqdn(),source_sha256=source_hashes,
        projection=None if projected is None else projected['diagnostics'],coupling_diagnostic=coupling,
        new_electronic_points=0,new_nuclear_eigensolves=0,BLAS_threads=4,
        reference='S0 harmonic vacuum; four saved S2 states; final harmonic spectator vacuum',
        embedding='ESALC tangent of saved four-coordinate chart plus positive harmonic complement',
        limitations=['No spectator-excited bands included','Active-bath Hamiltonian coupling not qualified',
            'Tangent embedding is not a nonlinear full-molecule wavefunction transport',
            'No all-mode anharmonic completeness or absolute rate claimed'],properties={})
    # Both property references are treated independently. State-resolved reverse
    # amplitudes are not a zero-temperature fluorescence spectrum from all levels.
    if args.handoff_only:
        frame=joint_quadratic_modes(fields,origin=.5*(fields[0].modes()[2]+fields[1].modes()[2]))
        common_omega=HESSIAN_EIGENVALUE_TO_CM*np.sqrt(np.diag(frame.states[0].force_constants_hartree))
        common_A=frame.transform*c/np.sqrt(common_omega)[None,:]
        driver_map=np.linalg.solve(Aq,common_A)[:4]
        importance=driver_map**2/np.sum(driver_map**2,axis=1)[:,None]
        coverage={}
        for fraction in (.9,.95,.99):
            union=set();per_driver=[]
            for row in importance:
                order=np.argsort(-row);count=int(np.searchsorted(np.cumsum(row[order]),fraction))+1
                selected=order[:count].tolist();union.update(selected);per_driver.append([i+1 for i in selected])
            coverage[str(fraction)]=dict(union_modes_1based=[i+1 for i in sorted(union)],per_driver_modes_1based=per_driver)
        q=[];p=[]
        for state in frame.states:
            kq,kp,*_=common_quadratic_coefficients(state,common_omega);q.append(kq);p.append(kp)
        np.savez_compressed(out/'optimized-common-frame.npz',transform=frame.transform,origin=frame.origin,
            reference_frequencies_cm=common_omega,kq_cm=q,kp_cm=p,
            state_force_hartree=[s.force_constants_hartree for s in frame.states],
            state_metric_inverse_amu=[s.metric_inverse_amu for s in frame.states],
            state_reference=[s.reference_esalc for s in frame.states],
            state_gradient=[np.zeros(27) if s.gradient_hartree is None else s.gradient_hartree for s in frame.states],
            s0_normal_to_common=np.linalg.solve(frame.transform,ti),
            s0_minimum_common=np.linalg.solve(frame.transform,si-frame.origin),
            electronic_reference_gap_cm=(s2['energy_hartree']-s0['energy_hartree'])*CM_PER_HARTREE,
            original_drivers_from_common_q=driver_map,driver_coordinate_variance_weights=importance)
        report['optimized_common_frame']=dict(converged=bool(frame.converged),
            relative_offdiagonal_norms=list(frame.relative_offdiagonal_norms),
            objective_history=list(frame.objective_history),driver_coverage=coverage,
            coverage_scope='diagonal common-reference HO variance screen, not anharmonic wavefunction convergence')
        report['quadratic_frequency_partitions']=[qualify_quadratic_frequency_partition(a,b) for a,b in zip(q,p)]
    for name,prop in [('absorption',absorption),('reverse-state-resolved',s2)]:
        _,back,_=gaussian_force_field_in_esalc(prop,definition)
        if prop['electronic']['electric_gradient_cartesian'] is None:
            raise ValueError('Complete optical derivatives required')
        h=prop['electronic']['electric_gradient_cartesian']@back
        qprop=evaluate_gic_values(definition,coordinates_angstrom=prop['coordinates_bohr']*BOHR)
        mu=prop['electronic']['transition_dipole_au']+h@(si-qprop)
        model=HarmonicVibronicModel(wi,omega,J,shift,gap,mu,h@ti/np.sqrt(wi)[None,:])
        source=gaussian_vacuum_coordinate_source(model,np.arange(4))
        np.savez_compressed(out/(name+'-model.npz'),wi=wi,wf=omega,J=J,shift=shift,gap=gap,
            mu=mu,gradient=model.transition_gradient_dimensionless_au)
        if args.handoff_only:
            old=json.loads((out/'result.json').read_text())['properties'][name]
            retained=sum(old['caps'][-1]['strengths']['FCHT'])
            full=source.diagnostics['full_initial_strength_components']['total']
            channel=sum(source.diagnostics['strength_components'].values())
            report['properties'][name]=dict(coordinate_source=source.diagnostics,
                retained_four_line_strength=retained,full_initial_strength=full,
                spectator_vacuum_channel_strength=channel,
                four_lines_fraction_of_full_strength=retained/full,
                spectator_vacuum_channel_fraction_of_full_strength=channel/full)
            continue
        caps=[]
        for cap in (8,12,16,20,24):
            basis=np.asarray(_shell_basis(4,cap),np.int64)
            coefficient=tensor[tuple(basis.T)]
            moments=gaussian_vacuum_operator_coefficients(model,np.arange(4),basis)
            fc=coefficient.conj().T@moments['FC'];ht=coefficient.conj().T@moments['HT']
            gram=coefficient.conj().T@coefficient
            caps.append(dict(cap=cap,products=len(basis),retained_norms=np.diag(gram).real.tolist(),
                maximum_gram_defect=float(abs(gram-vectors.conj().T@vectors).max()),
                strengths={k:v.tolist() for k,v in strengths(fc,ht).items()}))
        direct=[]
        for quadrature in ((80,24,24,28),(112,32,32,36)):
            grid=tensor_sine_dvr_quadrature_wavefunctions(vectors,bounds=meta['bounds'],
                basis_counts=counts,quadrature_counts=quadrature)
            values=source.evaluate(grid['points']/lengths[None,:])
            weights=np.sqrt(grid['weights'])/np.sqrt(np.prod(lengths))
            direct_fc=grid['weighted_wavefunctions'].conj().T@(weights[:,None]*values['FC'])
            direct_ht=grid['weighted_wavefunctions'].conj().T@(weights[:,None]*values['HT'])
            scalar_norm=float(np.sum(grid['weights']*values['envelope']**2)/np.prod(lengths))
            direct.append(dict(quadrature=list(quadrature),scalar_source_norm_inside_box=scalar_norm,
                strengths={k:v.tolist() for k,v in strengths(direct_fc,direct_ht).items()}))
            del grid,values
        denominator=max(float(np.sum(strengths(direct_fc,direct_ht)['FCHT'])),np.finfo(float).tiny)
        errors={k:float(np.max(abs(np.array(caps[-1]['strengths'][k])-direct[-1]['strengths'][k]))/denominator)
            for k in ('FC','HT','interference','FCHT')}
        np.savez_compressed(out/(name+'-moments.npz'),standard_fc=fc,standard_ht=ht,
            coordinate_fc=direct_fc,coordinate_ht=direct_ht,occupation_basis=basis,
            projected_vectors=coefficient,
            selected_line_wavenumbers_cm=gap+np.asarray(meta['energies_cm'])+.5*bath_omega.sum()-.5*wi.sum())
        report['properties'][name]=dict(coordinate_source=source.diagnostics,
            caps=caps,direct_quadratures=direct,component_errors_over_retained_FCHT=errors,
            retained_amplitude_comparison_passed=bool(max(errors.values())<1e-4 and caps[-1]['maximum_gram_defect']<1e-6),
            scope='selected spectator-ground lines; reverse strengths are state resolved')
        save(out/'progress.json',dict(status='running',completed_property=name))
    report['total_seconds']=perf_counter()-start
    save(out/('handoff-audit.json' if args.handoff_only else 'result.json'),report)
    save(out/'progress.json',dict(status='completed'))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
