"""Emission-domain qualification using frozen analytic torsions and an ESALC bath.

No electronic acquisition or parameter fit occurs. The two explicit rotor
coordinates replace their harmonic subspace; the complementary 88 coordinates
retain state-specific Wilson metrics and their full harmonic mode mixing.
The optical operator is FC in the explicit rotor space and FC/HT in the bath.
This factorized composite is identified explicitly in every result.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,socket,sys,time
import numpy as np
from scipy.linalg import eigh,null_space
from scipy.integrate import trapezoid
from scipy.fft import hfft,fftshift,fftfreq
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_smith import build_vibronic_esalc_chart,build_gic_b_matrix,evaluate_gic_values
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,gaussian_force_field_in_esalc,align_gaussian_vibronic_data
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState,harmonic_vibronic_from_esalc,PHASE_PER_CM_FS
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation

CM=219474.6313705


def rotor_tangent(xyz,plan):
    columns=[]
    for (left,right),ids in zip(plan['central_bonds'],plan['rotating_atom_indices_zero_based']):
        axis=xyz[right-1]-xyz[left-1];axis/=np.linalg.norm(axis);v=np.zeros_like(xyz);v[ids]=np.cross(axis,xyz[ids]-xyz[left-1]);columns.append(v.ravel())
    return np.array(columns).T


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','organic','output'):p.add_argument(key,type=Path)
    p.add_argument('--energy-bin-cm',type=float,default=1.);p.add_argument('--initial-prefix',default='torsion-thermal-sensitivity-44');p.add_argument('--basis-counts',type=int,nargs='+',default=[61,71]);p.add_argument('--executable',type=Path,required=True);p.add_argument('--fourier-module',type=Path,required=True);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(exist_ok=True);json.loads((a.root/'torsion-frozen-44.json').read_text());plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text());fit=json.loads((a.root/'torsion-fit-40/fit-report.json').read_text())['states']['S0'];c=next(c for c in fit['candidates'] if c['name']==fit['selected'])
    spec=importlib.util.spec_from_file_location('fourier_reference',a.fourier_module);ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref);surface=ref.MultiMinimumFourierSurface.from_dict(c['surface'])
    cache=a.output/'bath-correlation.npz';base_report=a.output/'bath-source.json'
    if cache.exists() and base_report.exists():
        metadata=json.loads(base_report.read_text());gap=metadata['electronic_gap_cm'];bath_modes=metadata['bath_modes'];active_error=metadata['active_bath_orthogonality']
    else:
        inputs=a.organic/'inputs';chart=build_vibronic_esalc_chart(inputs/'p-terphenyl.xyzin');states=[];data=[];backs=[];print('Native chart prepared',flush=True)
        for label in ('S0','S1'):
            d=read_gaussian_vibronic_data(next((inputs/'inputs').glob('p-terphenyl*'+label+'-f.fchk')))
            if data:d=align_gaussian_vibronic_data(d,data[0])
            else:d=align_gaussian_vibronic_data(d,dict(d,coordinates_bohr=np.asarray(chart.reference_coordinates_angstrom)/.529177210903))
            s,back,_=gaussian_force_field_in_esalc(d,chart);states.append(s);data.append(d);backs.append(back);print(label,'native field prepared',flush=True)
        # Common native-coordinate complement to the actual two rigid-rotor tangents.
        B=np.asarray(build_gic_b_matrix(chart,coordinates_angstrom=data[1]['coordinates_bohr']*.529177210903).rows)*.529177210903
        tangent=B@rotor_tangent(data[1]['coordinates_bohr'],plan);active=np.linalg.qr(tangent)[0];bath=null_space(active.T);projected=[]
        references=[s.reference_esalc.copy() for s in states]
        # Bath displacements compare geometries at the same absolute rotor
        # angles. Otherwise nonlinear rigid rotations leak into the bath shift.
        rotated=data[1]['coordinates_bohr'].copy()
        for j,((left,right),ids) in enumerate(zip(plan['central_bonds'],plan['rotating_atom_indices_zero_based'])):
            axis=rotated[right-1]-rotated[left-1];axis/=np.linalg.norm(axis);angle=np.deg2rad([37.07872-8.673265,-37.07931+8.670543][j]);r=rotated[ids]-rotated[left-1];rotated[ids]=rotated[left-1]+r*np.cos(angle)+np.cross(axis,r)*np.sin(angle)+(r@axis)[:,None]*axis*(1-np.cos(angle))
        references[1]=evaluate_gic_values(chart,coordinates_angstrom=rotated*.529177210903)
        for s,reference in zip(states,references):
            G=np.linalg.inv(bath.T@np.linalg.solve(s.metric_inverse_amu,bath));F=bath.T@s.force_constants_hartree@bath
            projected.append(ESALCHarmonicState((F+F.T)/2,(G+G.T)/2,bath.T@reference,s.coordinate_identity+'-two-rotor-bath',bath.T@s.gradient_hartree,s.label))
        electronic=data[1]['electronic'];gradient=electronic['electric_gradient_cartesian']@backs[1]@bath
        gap=(data[1]['energy_hartree']-data[0]['energy_hartree'])*CM
        model=harmonic_vibronic_from_esalc(*projected,electronic_gap_cm=gap,transition_dipole_au=electronic['transition_dipole_au'],transition_gradient_esalc_au=gradient,transition_reference_esalc=bath.T@references[1])
        np.savez(a.output/'bath-model.npz',wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,J=model.mode_map,shift=model.final_shift_dimensionless,mu=model.transition_dipole_au,gradient=model.transition_gradient_dimensionless_au,gap=model.electronic_gap_cm)
        bath_modes=len(model.initial_frequencies_cm);active_error=float(abs(active.T@bath).max())
        base_report.write_text(json.dumps(dict(electronic_gap_cm=gap,bath_modes=bath_modes,active_bath_orthogonality=active_error),indent=2)+'\n')
    times=np.arange(4097)*.25;cache=a.output/'bath-correlation.npz'
    if cache.exists():z=np.load(cache);bathcorr=z['correlation'];origin=float(z['origin'])
    else:
        z=harmonic_vibronic_correlation(model,times,temperature_K=298.15,kind='emission',include_origin=False,backend='cpp',native_executable=a.executable);bathcorr=z['correlation'];origin=z['origin_cm'];np.savez(cache,correlation=bathcorr,origin=origin)
    # Same absolute ring-plane chart on both surfaces. The sine bases therefore
    # have identical support; state-specific origins enter only the S0 PES/metric.
    phase1=np.deg2rad([8.673265,-8.670543]);phase0=np.deg2rad([37.07872,-37.07931]);offset=phase1-phase0
    blocks=_read_fchk_blocks(Path(fit['observations'][0]['path']));rotor=RigidRotorMetric(np.asarray(blocks['Current cartesian coordinates']).reshape(-1,3),np.asarray(blocks['Real atomic weights'])*1822.888486209,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']))
    report=dict(host=socket.getfqdn(),authorization='User approved emission-domain qualification; QM budget unchanged at 44',new_electronic_jobs=0,energy_bin_cm=a.energy_bin_cm,global_S1_fit_qualified=False,temperature_K=298.15,model='two coupled rigid torsions times 88-mode ESALC harmonic bath; FC rotor operator and FC/HT bath operator',torsion_source_sha256=hashlib.sha256((a.root/'torsion-frozen-44.json').read_bytes()).hexdigest(),S1_candidate=48,initial_checkpoint_prefix=a.initial_prefix,S0_candidate=fit['selected'],electronic_gap_cm=gap,phase_offset_radian=offset.tolist(),bath_modes=bath_modes,active_bath_orthogonality=active_error,cases=[])
    for count in a.basis_counts:
        start=time.monotonic();target=a.output/f'S0-basis{count}.npz';initial=np.load(a.root/f'{a.initial_prefix}-basis{count}.npz');
        if str(initial['source_sha256'])!=report['torsion_source_sha256']:raise ValueError('Initial checkpoint source mismatch')
        e1=initial['energies_cm'];v1=initial['sine_coefficients'];bounds=initial['bounds'];bounds[0,1]
        if target.exists():z=np.load(target);e0=z['energies_cm'];v0=z['sine_coefficients']
        else:
            cached={}
            def metric(q):
                if not cached:cached['fields']=rotor.fields(q+offset)
                return cached['fields']
            def potential(q):return np.array([surface.derivatives(x+offset)[0]*CM for x in q])
            op=CurvilinearSineDVR(bounds,[count]*2,[2*count+1]*2,lambda q:metric(q)[0],lambda q:metric(q)[1],potential)
            size=count*count;unit=np.eye(size).reshape(count,count,size);A=op._transform(unit).reshape(-1,size);D=[op._transform(unit,j).reshape(-1,size)-op.connection[...,j].reshape(-1,1)*A for j in range(2)];G=op.metric.reshape(-1,2,2);H=A.T@(op.potential.ravel()[:,None]*A)
            for i in range(2):H+=.5*D[i].T@sum(G[:,i,j,None]*D[j] for j in range(2))
            e0,v0=eigh((H+H.T)/2,check_finite=False,driver='evd');np.savez(target,energies_cm=e0,sine_coefficients=v0);del unit,A,D,H,op
        weight=np.exp(-(e1-e1[0])/(.6950348004861274*298.15));weight/=weight.sum();keep=np.searchsorted(np.cumsum(weight),1-1e-9)+1
        overlap=v0.T@v1[:,:keep];strength=overlap**2*weight[None,:keep];energy=e1[None,:keep]-e0[:,None]
        # One-cm bins are well below the fixed Gaussian sigma=100 cm^-1.
        bins=np.arange(-50000.,20000.+a.energy_bin_cm,a.energy_bin_cm);hist=np.histogram(energy,bins=bins,weights=strength)[0];centers=(bins[:-1]+bins[1:])/2
        nz=np.flatnonzero(hist>1e-15);corr=np.zeros(len(times),complex)
        for ids in np.array_split(nz,max(1,len(nz)//256)):corr+=hist[ids]@np.exp(-1j*PHASE_PER_CM_FS*centers[ids,None]*times)
        spacing=PHASE_PER_CM_FS*.25;signal=corr*bathcorr*np.exp(-.5*(100*PHASE_PER_CM_FS*times)**2);density=fftshift(hfft(signal.conj()))*spacing/(2*np.pi);axis=fftshift(2*np.pi*fftfreq(len(density),d=spacing))+origin;photon=axis;valid=(photon>14000)&(photon<52000)
        np.savetxt(a.output/f'emission-basis{count}.tsv',np.c_[photon[valid],density[valid]],header='photon_cm dipole_strength_density')
        y=density[valid];x=photon[valid];norm=y/trapezoid(y,x);row=dict(basis_per_torsion=count,thermal_states_retained=int(keep),discarded_population=float(weight[keep:].sum()),torsional_FC_sum=float(strength.sum()),histogram_sum=float(hist.sum()),raw_peak_cm=float(x[np.argmax(y)]),centroid_cm=float(trapezoid(x*norm,x)),elapsed_seconds=time.monotonic()-start)
        if report['cases']:
            previous=np.loadtxt(a.output/f"emission-basis{report['cases'][-1]['basis_per_torsion']}.tsv");yp=previous[:,1]/trapezoid(previous[:,1],previous[:,0]);row['previous_basis_profile_L1']=float(trapezoid(abs(norm-yp),x));row['previous_basis_peak_normalized_difference']=float(abs(norm-yp).max()/norm.max())
        report['cases'].append(row);(a.output/'qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(row,flush=True)
    report['status']='emission-profiles-computed-awaiting-observable-controls';(a.output/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
