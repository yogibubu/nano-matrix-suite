"""Same-checkpoint Cartesian AH/FC+HT comparison for completed GDV spectra.

The normal modes, Eckart alignment and harmonic engine are existing general
owners. GDV's final-state HT reference is retained explicitly; no ESALC field
is substituted for this matched-input executable check.
"""
from pathlib import Path
import argparse,hashlib,json,re,socket
import numpy as np
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,align_gaussian_vibronic_data
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native import write_native_harmonic_input,execute_prepared_native_harmonic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('initial_fchk','final_fchk','external','output','executable'):p.add_argument('--'+key.replace('_','-'),type=Path,required=True)
    p.add_argument('--zero-temperature-column',action='store_true')
    p.add_argument('--gdv-source-index-audit',type=Path,
        help='Optional installed l718.F: retain a separate source-derived FFT index diagnostic')
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    log=a.external.read_text()
    if 'Normal termination of Gaussian' not in log:raise ValueError('Completed GDV record required')
    if 'Approx. of the electronic transition moment(s): FCHT' not in log:raise ValueError('Explicit FC+HT external result required')
    temperature=float(re.search(r'Temperature of simulation:\s*([\d.]+)',log)[1])
    if a.zero_temperature_column:temperature=0.
    initial=read_gaussian_fchk(a.initial_fchk);final=read_gaussian_fchk(a.final_fchk)
    di=read_gaussian_vibronic_data(a.initial_fchk);df=align_gaussian_vibronic_data(read_gaussian_vibronic_data(a.final_fchk),di)
    mass=initial.masses_amu;n=len(initial.harmonic_frequencies_cm);atoms=len(mass)
    ui=gaussian_cartesian_modes_to_mass_weighted(initial.normal_modes,mass)
    uf=gaussian_cartesian_modes_to_mass_weighted(final.normal_modes,mass)
    rotation=np.asarray(df['alignment']['rotation']);uf=np.einsum('tac,cd->tad',uf.reshape(n,atoms,3),rotation).reshape(n,3*atoms)
    j=uf@ui.T;scale=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE)
    k=uf@(np.sqrt(mass)[:,None]*(di['coordinates_bohr']-df['coordinates_bohr'])).ravel()/scale
    wi=initial.harmonic_frequencies_cm;wf=final.harmonic_frequencies_cm;shift=np.sqrt(wf)*k
    electronic=df['electronic'];derivative=electronic['electric_gradient_cartesian']
    if derivative is None:raise ValueError('Stored Cartesian transition derivatives required')
    # GDV performs HT about the final state for absorption. Project there,
    # then express the same linear operator in initial dimensionless modes.
    hfinal=(derivative/np.sqrt(np.repeat(mass,3))[None,:])@uf.T*scale/np.sqrt(wf)[None,:]
    mu=electronic['transition_dipole_au']+hfinal@shift
    gradient=hfinal@(np.sqrt(wf)[:,None]*j/np.sqrt(wi)[None,:])
    model=HarmonicVibronicModel(wi,wf,j,shift,(df['energy_hartree']-di['energy_hartree'])*CM_PER_HARTREE,mu,gradient)
    part=log[log.index('Final Spectrum'):]
    rows=[line.split() for line in part.splitlines() if re.match(r'^\s+[\d.]+\s+[-+\d.]+[DE][-+]\d+',line) and len(line.split()) in (2,3)]
    external=np.array([[float(row[0]),float(row[1 if a.zero_temperature_column else -1].replace('D','E'))] for row in rows])
    if len(external)<16 or np.any(np.diff(external[:,0])<=0):raise ValueError('Ordered external Fourier spectrum required')
    a.output.mkdir(parents=True,exist_ok=True)
    results={}
    for label,step,points in [('base',.25,4097),('fine',.125,8193)]:
        path=a.output/(label+'.dat');prefix=a.output/label
        write_native_harmonic_input(model,path,method='TD',operator='FCHT',temperature_K=temperature,
            gaussian_sigma_cm=100.,time_step_fs=step,time_points=points,fft_padding_factor=4,
            lower_cm=float(external[0,0]),upper_cm=float(external[-1,0]),grain_cm=2.)
        record=prefix.with_name(prefix.name+'-result.json')
        results[label]=json.loads(record.read_text()) if record.exists() else execute_prepared_native_harmonic(path,prefix,executable=a.executable,blas_threads=1)
    native=np.loadtxt(a.output/'fine-spectrum.tsv',skiprows=1);base=np.loadtxt(a.output/'base-spectrum.tsv',skiprows=1)
    predicted=np.interp(external[:,0],native[:,0],native[:,1]);axis=external[:,0]
    errors=dict(maximum_over_external_peak=float(max(abs(predicted-external[:,1]))/max(external[:,1])),
        integrated_absolute_over_external_area=float(np.trapezoid(abs(predicted-external[:,1]),axis)/np.trapezoid(external[:,1],axis)),
        native_to_external_area=float(np.trapezoid(predicted,axis)/np.trapezoid(external[:,1],axis)),
        native_half_step_peak=float(max(abs(native[:,1]-base[:,1]))/max(native[:,1])))
    np.savez_compressed(a.output/'profiles.npz',wavenumbers_cm=axis,native=predicted,gdv=external[:,1])
    np.savez(a.output/'model.npz',wi=wi,wf=wf,J=j,shift=shift,gap=model.electronic_gap_cm,mu=mu,gradient=gradient)
    report=dict(host=socket.getfqdn(),modes=n,temperature_K=temperature,operator='FC+HT',model='Cartesian Eckart AH',
        HT_reference='final electronic state, retained in both programs',origin_cm=model.origin_cm,
        GDV_origin_cm=float(re.search(r'Energy of the 0-0 transition:\s*([-\d.]+)',log)[1]),
        derivative_zero_cartesian_columns=electronic['derivative_zero_cartesian_columns'],
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.initial_fchk,a.final_fchk,a.external)},
        new_electronic_jobs=0,normalization='absolute molar extinction; no energy, area or peak fit',profile_errors=errors,execution=results)
    if 'General framework: TIME-INDEPENDENT' in log:
        pattern=r'Energy\s*=\s*([-+\d.]+)\s+cm\^-1:\s*\|([^>]*)>\s*->\s*\|([^>]*)>\s*\n\s*-> Intensity\s*=\s*([-+\d.EeDd]+)\s*\(DipStr\s*=\s*([-+\d.EeDd]+)\)'
        entries=re.findall(pattern,log)
        def occupation(label):
            q=np.zeros(n,dtype=np.int64)
            for mode,value in re.findall(r'(\d+)\^(\d+)',label):q[int(mode)-1]=int(value)
            return q
        states=np.array([np.r_[occupation(x[1]),occupation(x[2])] for x in entries],dtype=np.int64)
        if not len(states):raise ValueError('Expected GDV TI assignments')
        from matrix_trinity.vibronic_native_kernels import NativeKernels
        from matrix_trinity.vibronic_selection import PackedHermiteCache
        library=NativeKernels(str(a.executable)+'.kernels.so')
        gaussian=library.prepare_dipole(model,temperature)
        cache=PackedHermiteCache(gaussian,gaussian['ht_linear'],2000000,int(max(states.max(),1)),native_library=library)
        ids,exhausted=cache.evaluate(states)
        if exhausted:raise MemoryError('Finite assignment check exceeded its recurrence budget')
        amplitudes=library.amplitudes(states,ids,cache.values[:cache.count],model.transition_dipole_au,gaussian['ht_constant'],gaussian['ht_linear'])
        physical=amplitudes[:,4];printed=np.array([float(x[4].replace('D','E')) for x in entries])
        excitation=states[:,n:]@wf-states[:,:n]@wi
        # Very weak printed strengths retain too few digits for relative errors.
        robust=printed>max(printed)*1e-6
        assignment_rows=[dict(initial=states[k,:n].tolist(),final=states[k,n:].tolist(),GDV_excitation_cm=float(x[0]),
            native_excitation_cm=float(excitation[k]),GDV_DipStr=float(printed[k]),native_DipStr=float(physical[k])) for k,x in enumerate(entries)]
        report['matched_TI_assignments']=dict(count=len(entries),robust_relative_count=int(sum(robust)),
            maximum_energy_error_cm=float(max(abs(excitation-np.array([float(x[0]) for x in entries])))),
            maximum_strength_error_over_largest_printed=float(max(abs(physical-printed))/max(printed)),
            maximum_relative_strength_error=float(max(abs(physical[robust]/printed[robust]-1))),
            cache_integrals=cache.count)
        (a.output/'matched-assignments.json').write_text(json.dumps(assignment_rows,indent=2)+'\n')
    if a.gdv_source_index_audit:
        source=a.gdv_source_index_audit.read_text()
        if ('RIndex+F0D5' not in source or 'RIndex-F0D5-RTDPts' not in source):
            raise ValueError('The audited FFT indexing formulas are absent from this GDV source')
        input_text=a.external.with_suffix('.gjf').read_text()
        time_seconds=float(re.search(r'(?i)\bTime\s*=\s*([\d.dDeE+\-]+)',input_text)[1].replace('d','e').replace('D','E'))
        interval=1/(time_seconds*2.99792458e10)
        # FFT index k=i-1 on the positive branch and k=i-1-N on the
        # negative branch. These source formulas label them i+1/2 and
        # i-1/2-N, respectively. This is not a spectrum-fitted translation.
        corrected_axis=axis-np.where(axis>report['GDV_origin_cm'],1.5,.5)*interval
        corrected_external=external[:,1]*corrected_axis/axis
        keep=(corrected_axis>=native[0,0])&(corrected_axis<=native[-1,0])
        diagnostic_native=np.interp(corrected_axis[keep],native[:,0],native[:,1])
        diagnostic_external=corrected_external[keep];diagnostic_axis=corrected_axis[keep]
        report['GDV_FFT_index_audit']=dict(source_sha256=hashlib.sha256(a.gdv_source_index_audit.read_bytes()).hexdigest(),
            source_routine='TDOPDn, spectral reordering loops 500/600',
            grid_spacing_cm=interval,positive_branch_offset_bins=1.5,negative_branch_offset_bins=.5,
            fitted_parameters=0,raw_axis_and_errors_preserved=True,
            photon_prefactor_reexpressed_on_corrected_axis=True,
            maximum_over_external_peak=float(max(abs(diagnostic_native-diagnostic_external))/max(diagnostic_external)),
            integrated_absolute_over_external_area=float(np.trapezoid(abs(diagnostic_native-diagnostic_external),diagnostic_axis)/np.trapezoid(diagnostic_external,diagnostic_axis)))
        np.savez_compressed(a.output/'source-index-diagnostic.npz',wavenumbers_cm=diagnostic_axis,
            native=diagnostic_native,gdv_index_reexpressed=diagnostic_external)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
