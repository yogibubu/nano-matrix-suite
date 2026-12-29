"""TRINITY public entry point for retained full electronic-response spectra."""
from __future__ import annotations

import platform


def compare_electronic_spectra(energies,working,verified,settings):
    """Use TRINITY's existing positive-profile and resolved-band controls."""
    import numpy as np
    from .spectral_metrics import spectral_window_convergence
    e,a,b=map(np.asarray,(energies,working,verified))
    tolerance=float(settings['observable_relative_tolerance'])
    result=spectral_window_convergence(e,e*a.imag,e*b.imag,
        position_tolerance=float(settings['peak_position_tolerance_eV']),
        band_strength_tolerance=tolerance,profile_tolerance=tolerance)
    relative=float(np.max(abs(a-b)/np.maximum(abs(b),1e-12*np.max(abs(b)))))
    result['maximum_relative_complex_alpha_change']=relative
    result['stable']=bool(result['passed'] and relative<=tolerance)
    result['working_residual']=settings['working_residual']
    result['verification_residual']=settings['verification_residual']
    result['observable']='Absorption proportional to energy times Im(alpha), and complex alpha'
    return result


def run_electronic_spectrum(request):
    """Run a checkpointed PySCF full X/Y spectrum without new SCF work.

    The request freezes the electronic model, frequency grid, damping and
    acceptance gates. Heavy work requires an explicitly matching compute host.
    """
    if request.get('schema')!='matrix.trinity.electronic_spectrum_request.v1':
        raise ValueError('TRINITY requires electronic_spectrum_request.v1')
    if platform.node().lower()!=str(request['compute_host']).lower():
        raise RuntimeError('Authorized compute host identity mismatch')
    required=('cache','fchk','model','output','mo_cache','threads','memory_mb','axis',
              'energies_eV','damping_hartree','max_products','relative_residual_tolerance',
              'minimum_imaginary_alpha','reference','max_blocks','restart','recycle_space','anchor_tolerance')
    missing=[key for key in required if key not in request]
    if missing:raise ValueError('Missing frozen spectrum settings: '+', '.join(missing))
    if request['threads']<1 or request['memory_mb']<1:raise ValueError('Positive compute budgets required')
    from matrix_pyscf.retained_spectrum import run_retained_spectrum
    return dict(run_retained_spectrum(request,spectrum_comparison=compare_electronic_spectra),owner='TRINITY',
                schema='matrix.trinity.electronic_spectrum_result.v1')


def export_electronic_spectrum(spectrum,qualification,output,*,title=None,working=None):
    """Export a qualified damped spectrum without fitting or broadening.

    Both absorption (proportional to energy Im(alpha)) and complex alpha
    retain the exact supplied grid. An optional working-threshold curve
    shows numerical convergence, not a second physical model.
    """
    import json
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads(Path(qualification).read_text())
    if not report.get('complete') or not report.get('convergence_comparison',{}).get('stable'):
        raise ValueError('A complete, independently qualified stable spectrum is required')
    with np.load(spectrum,allow_pickle=False) as data:
        energy,alpha,residual=[data[k] for k in ('energy_eV','alpha_au','full_space_relative_residual')]
    if (energy.ndim!=1 or len(energy)<2 or alpha.shape!=energy.shape or residual.shape!=energy.shape
            or not all(np.isfinite(v).all() for v in (energy,alpha,residual))
            or np.any(np.diff(energy)<=0) or np.any(energy<=0)
            or residual.max()>=report['relative_residual_tolerance']
            or not np.isclose(residual.max(),report['maximum_full_space_residual'],rtol=1e-8,atol=1e-14)):
        raise ValueError('Spectrum arrays differ from the qualified response')
    prior=None
    if working is not None:
        with np.load(working,allow_pickle=False) as data:
            if not np.array_equal(data['energy_eV'],energy):raise ValueError('Convergence grids differ')
            prior=np.asarray(data['alpha_au'])
        if prior.shape!=alpha.shape or not np.isfinite(prior).all():
            raise ValueError('Invalid working-threshold spectrum')
    with plt.rc_context({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
                         'axes.spines.right':False}):
        fig,axes=plt.subplots(2,1,figsize=(6.3,5.3),sharex=True,layout='constrained')
        axes[0].plot(energy,energy*alpha.imag,color='#22304d',lw=1.5,label=r'$10^{-6}$ residual')
        if prior is not None:
            axes[0].plot(energy,energy*prior.imag,color='#b08a3e',ls='--',lw=1.,label=r'$10^{-5}$ residual')
        axes[0].set_ylabel(r'$E\,\mathrm{Im}\,\bar\alpha$ (eV bohr$^3$)')
        axes[0].legend(frameon=False)
        axes[1].plot(energy,alpha.real,color='#22304d',label=r'Re $\bar\alpha$')
        axes[1].plot(energy,alpha.imag,color='#7a2e3a',ls='--',label=r'Im $\bar\alpha$')
        axes[1].set_ylabel(r'Polarizability (bohr$^3$)')
        axes[1].set_xlabel('Photon energy (eV)');axes[1].legend(frameon=False)
        if title:axes[0].set_title(title,fontsize=11)
        target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(target);plt.close(fig)
    return dict(owner='TRINITY',output=str(target),points=len(energy),new_scf=False,
                interpolation=False,additional_broadening=False)


def compare_retained_electronic_spectra(request):
    """Compare saved references and frozen models through existing pole owners.

    Restore the validated full-response reduction, never diagonalize or run
    SCF. Shared saved frequency nodes avoid interpolation. Electronic-space
    differences remain explicit, rather than being attributed to the basis.
    """
    import csv
    import json
    from pathlib import Path
    import numpy as np
    from scipy.integrate import trapezoid
    from scipy.signal import find_peaks
    from matrix_core.atomic_io import atomic_json_write
    from matrix_gfn2.optical_response import FullOpticalResponseModel
    from matrix_gfn2.response_embedding import TDAPoleResponse
    from .spectral_metrics import spectral_profile_distances
    if request.get('schema')!='matrix.trinity.electronic_spectrum_comparison.v1':
        raise ValueError('A retained electronic-spectrum comparison request is required')
    if platform.node().lower()!=request['compute_host'].lower():
        raise RuntimeError('Authorized compute host identity mismatch')
    out=Path(request['output']);out.mkdir(parents=True,exist_ok=True)
    gamma=float(request['damping_hartree']);h=27.211386245988
    if not np.isfinite(gamma) or gamma<=0:raise ValueError('Positive damping required')
    qualification=json.loads(Path(request['aug_qualification']).read_text())
    if not qualification.get('complete'):raise ValueError('The augmented response is not complete')
    with np.load(request['aug_spectrum'],allow_pickle=False) as data:
        aug_grid,aug_alpha=data['energy_eV'],data['alpha_au']
    with np.load(request['ca_spectrum'],allow_pickle=False) as data:
        ca_grid=data['grid_ev'];ca_alpha=data['alpha_au']
    # Use the intersection of exact saved nodes, not an interpolated spectrum.
    ids=np.abs(aug_grid[:,None]-ca_grid[None,:]).argmin(axis=1)
    keep=np.abs(aug_grid-ca_grid[ids])<1e-10
    grid=aug_grid[keep];alpha_aug=aug_alpha[keep];alpha_ca=ca_alpha[ids[keep]]
    if len(grid)<2 or np.any(np.diff(grid)<=0):raise ValueError('No common spectral grid')
    baseline=request['baseline']
    laser=1239.8419843320026/514.5
    if 'spectrum' in baseline:
        qualified=json.loads(Path(baseline['qualification']).read_text())
        if (not qualified.get('complete') or
                qualified.get('kernel',{}).get('metadata',{}).get('orbital_truncation') is not False
                or baseline['orbital_gap_window_eV'] is not None):
            raise ValueError('The matched baseline requires a qualified complete-space spectrum')
        with np.load(baseline['spectrum'],allow_pickle=False) as data:
            other_grid,other_alpha,other_residual=[data[k] for k in
                ('energy_eV','alpha_au','full_space_relative_residual')]
        if (other_residual.max()>=qualified['relative_residual_tolerance'] or
                not np.isclose(other_residual.max(),qualified['maximum_full_space_residual'],rtol=1e-8,atol=1e-14)):
            raise ValueError('Baseline spectrum differs from its qualification')
        ids=np.abs(grid[:,None]-other_grid[None,:]).argmin(axis=1)
        if np.max(abs(grid-other_grid[ids]))>1e-10:raise ValueError('No identical complete-space frequency grid')
        alpha_def2=other_alpha[ids]
        laser_index=int(np.argmin(abs(other_grid-laser)))
        if abs(other_grid[laser_index]-laser)>1e-12:raise ValueError('Exact laser node is absent')
        alpha_laser=other_alpha[laser_index]
        space_note='Both DFT spectral references and both laser/SERS controls retain complete occupied-virtual spaces; differences include orbital basis and associated ECP.'
    else:
        with np.load(baseline['matrices'],allow_pickle=False) as data:
            minus,plus,dipole=data['minus'],data['plus'],data['dipole']
        # Retain exact orbital-gauge dipoles for checkpoint fingerprinting.
        with np.load(baseline['density'],allow_pickle=False) as data:
            retained_dipole=data['dipole']
        if retained_dipole.shape!=dipole.shape or not np.allclose(retained_dipole,dipole,rtol=0,atol=1e-9):
            raise ValueError('Retained def2 dipole gauge differs from its matrix reference')
        vertices=np.zeros((len(dipole),3));vertices[:,0]=np.sqrt(2)*retained_dipole
        model=FullOpticalResponseModel((plus+minus)*.5,(plus-minus)*.5,vertices)
        model.restore_checkpoint(baseline['checkpoint'])
        poles=model.solve()
        alpha_def2=poles.polarizability(grid/h,gamma)[:,0,0]
        alpha_laser=poles.polarizability(np.array([laser/h]),gamma)[0,0,0]
        space_note='Spectral curves compare the published 80-eV def2 reference with the complete aug space; laser and SERS basis controls are untruncated for both.'
    expected=complex(*baseline['reference_alpha_514_au'])
    reference_error=float(abs(alpha_laser-expected)/abs(expected))
    if reference_error>1e-6:raise ValueError('Saved def2 response did not reproduce its reference')
    with np.load(request['se_poles'],allow_pickle=False) as data:
        se=TDAPoleResponse(data['energies_hartree'],data['transition_dipoles_au'])
    alpha_se=np.trace(se.polarizability(grid/h,gamma),axis1=-2,axis2=-1)/3
    se_laser=np.trace(se.polarizability(np.array([laser/h]),gamma)[0])/3
    ca_record=json.loads(Path(request['ca_result']).read_text())['best']
    ca_laser=complex(*ca_record['alpha_bohr3'][ca_record['wavelength_nm'].index(514.5)])
    curves={'def2-SVP':alpha_def2,'aug-cc-pVDZ-PP':alpha_aug,'CA':alpha_ca,'SE':alpha_se}
    profiles={name:grid*value.imag for name,value in curves.items()}
    spectra={}
    for name,value in profiles.items():
        peaks=find_peaks(value,prominence=.01*value.max())[0]
        spectra[name]=dict(maximum_energy_eV=float(grid[np.argmax(value)]),
            maximum_profile=float(value.max()),resolved_maxima_eV=grid[peaks].tolist(),areas={})
        for label,left,right in [('1-3',1.,3.),('3-4.2',3.,4.2),('4.2-6',4.2,6.),('1-6',1.,6.)]:
            take=(grid>=left-1e-10)&(grid<=right+1e-10)
            spectra[name]['areas'][label]=float(trapezoid(value[take],grid[take]))
    reference=profiles['def2-SVP'];candidate=profiles['aug-cc-pVDZ-PP']
    shape=spectral_profile_distances(grid,reference,candidate)
    spectral_errors={}
    for ref in ('def2-SVP','aug-cc-pVDZ-PP'):
        denominator=trapezoid(profiles[ref]**2,grid)
        spectral_errors[ref]={name:float(np.sqrt(trapezoid((profiles[name]-profiles[ref])**2,grid)/denominator))
                              for name in ('CA','SE')}
    point_controls={}
    for metal,files in request['untruncated_controls'].items():
        old=json.loads(Path(files['def2']).read_text());new=json.loads(Path(files['aug']).read_text())
        if old.get('orbital_gap_window_ev') is not None or new.get('orbital_gap_window_ev') is not None:
            raise ValueError('The matched laser control requires complete orbital spaces')
        a,b=complex(*old['alpha_514_au']),complex(*new['alpha_514_au'])
        point_controls[metal]=dict(def2_alpha=[a.real,a.imag],aug_alpha=[b.real,b.imag],
            real_change_percent=float(100*(b.real/a.real-1)),imag_change_percent=float(100*(b.imag/a.imag-1)))
    rows=list(csv.DictReader(Path(request['basis_sers_csv']).open()))
    full_rows=json.loads(Path(request['full_sers_json']).read_text())['rows']
    sers={}
    for metal in ('Ag','Au'):
        values={}
        for basis in ('def2-SVP','aug-cc-pVDZ-PP'):
            row=next(r for r in rows if r['metal']==metal and r['basis']==basis and
                r['model']=='complete induced density' and r['channel']=='normal-normal' and r['band']=='1')
            values[basis]=float(row['enhancement'])
        for name,label in [('CA','Classical qmuQ'),('SE','XTB qmuQ')]:
            row=next(r for r in full_rows if r['metal']==metal and r['model']==label and
                r['band']=='1' and r['channel']=='normal-normal' and
                r['metal_response']=='full' and r['molecular_response']=='full')
            value=float(row['enhancement']);values[name]=value
            values[name+'_error_aug_percent']=100*(value/values['aug-cc-pVDZ-PP']-1)
        values['basis_change_percent']=100*(values['aug-cc-pVDZ-PP']/values['def2-SVP']-1)
        sers[metal]=values
    a_aug=complex(*point_controls['Ag']['aug_alpha'])
    result=dict(schema='matrix.trinity.electronic_spectrum_comparison_result.v1',owner='TRINITY',
        points=len(grid),damping_hartree=gamma,new_scf=False,new_diagonalization=False,
        interpolation=False,fitted_shift=False,intensity_rescaled=False,
        orbital_gap_windows_eV={'def2-SVP':baseline['orbital_gap_window_eV'],'aug-cc-pVDZ-PP':None},
        space_caveat=space_note,
        def2_reference_relative_error=reference_error,spectra=spectra,
        shape_distances=shape,damped_profile_relative_L2_errors=spectral_errors,
        untruncated_514_controls=point_controls,sers=sers,
        model_alpha_514_au={'CA':[ca_laser.real,ca_laser.imag],'SE':[se_laser.real,se_laser.imag]},
        model_complex_alpha_error_to_aug_percent={name:100*abs(value-a_aug)/abs(a_aug)
                                               for name,value in [('CA',ca_laser),('SE',se_laser)]})
    np.savez(out/'common-damped-spectra.npz',energy_eV=grid,**{name.replace('-','_'):a for name,a in curves.items()})
    atomic_json_write(out/'comparison.json',result,allow_nan=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(2,1,figsize=(6.3,5.5),sharex=True,layout='constrained')
        for name,color,style in [('def2-SVP','#22304d','--'),('aug-cc-pVDZ-PP','#22304d','-'),
                                 ('CA','#b08a3e','-'),('SE','#7a2e3a','-.')]:
            axes[0].plot(grid,profiles[name],color=color,ls=style,lw=1.3,label=name)
        for name,color,style in [('def2-SVP','#22304d','--'),('aug-cc-pVDZ-PP','#22304d','-')]:
            axes[1].plot(grid,curves[name].real,color=color,ls=style,lw=1.3,label=name)
        axes[0].set_ylabel(r'$E\,\mathrm{Im}\,\bar\alpha$ (eV bohr$^3$)');axes[0].legend(frameon=False)
        axes[1].set_ylabel(r'Re $\bar\alpha$ (bohr$^3$)');axes[1].legend(frameon=False)
        axes[1].set_xlabel('Photon energy (eV)')
        fig.savefig(out/'basis-spectrum-comparison.pdf');plt.close(fig)
    return result
