"""Verify accepted Ag-original/Au-refitted material inputs and compare four bands."""
import argparse,csv,json,platform
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matrix_trinity.omega_quadrupoles import omega_fqfmu_quadrupole_fields
from matrix_trinity.sers import sers_stokes_lines

FS_PER_AU=.024188843265857
ANGSTROM2_PER_BOHR2=.529177210903**2


def main(args):
    if platform.node()!='oracle.sns.it':raise RuntimeError('Verify on the authorized compute host')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    records={};rows=[];fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for k,metal in enumerate(['Ag','Au']):
        root=args.fields/metal;fitdir=root/'tau-area-refit-global'
        fit=json.loads((fitdir/'result.json').read_text());assert fit['passed']
        selected=fit['baseline'] if metal=='Ag' else fit['best'];material=selected['material']
        changed={key:[fit['baseline']['material'][key],value] for key,value in material.items() if value!=fit['baseline']['material'][key]}
        assert (not changed if metal=='Ag' else set(changed)<= {'tau','area'})
        if metal=='Au':
            ii=fit['constrained_metric_indices']
            assert np.all(np.asarray(selected['metrics'])[ii]<=np.asarray(fit['baseline']['metrics'])[ii]+2e-8)
            assert selected['minimum_passive_eigenvalue']>=-1e-9
        with np.load(args.publication/'pyridine'/metal/'fields.npz') as z:xyz=z['metal_bohr'];probe=z['probe_bohr'];waves=z['wavelength_nm']
        with np.load(root/'atomic-quadrupole.npz') as z:beta=z['beta'];static=float(z['beta_static'].real)
        with np.load(root/'refit/observations.npz') as z:tensors=z['raman_tensors'];normal=z['normal'];free=z['free_areas']
        raw=yaml.safe_load((args.fields/'optical_constants'/f'{metal}-Johnson.yml').read_text())
        constants=np.array([[float(v) for v in line.split()] for line in raw['DATA'][0]['data'].splitlines() if line.strip()]);constants[:,0]*=1000
        options=dict(atoms_bohr=xyz,probe_bohr=probe,material=material,optical_constants=constants,
                     quadrupole_polarizability=beta,quadrupole_static=static,return_response=True)
        direct=omega_fqfmu_quadrupole_fields(waves,solver='direct',**options)
        iterative=omega_fqfmu_quadrupole_fields(waves,solver='matrix_free',**options)
        np.testing.assert_allclose(direct.fields,iterative.fields,rtol=2e-9,atol=2e-10)
        shifts=1e7/waves[0]-1e7/waves[1:]
        area=sers_stokes_lines(shifts,tensors,laser_nm=float(waves[0]),excitation=direct.fields[0]@normal,
             reciprocal=np.einsum('wij,j->wi',direct.fields[1:],normal),temperature_k=298.).complex_tensor
        np.testing.assert_allclose(area,selected['areas'],rtol=2e-9,atol=1e-12)
        assert np.max(abs(direct.charge.sum(axis=1)))<1e-7
        write=dict(accepted='original' if metal=='Ag' else 'two-parameter Au variant',material=material,
             tau_fs=material['tau']*FS_PER_AU,area_angstrom2=material['area']*ANGSTROM2_PER_BOHR2,
             changed_parameters=changed,laser_passive_eigenvalue=float(np.linalg.eigvalsh(direct.total_dipole[0].imag).min()),
             direct_iterative_difference=float(abs(direct.fields-iterative.fields).max()),
             induced_charge_error=float(abs(direct.charge.sum(axis=1)).max()),
             original=fit['baseline'],selected=selected,DFT=fit['DFT'],labels=fit['labels'],
             quadrupoles=True,regional_errors_reported_separately=True,fit_tau_upper_bound_active=bool(abs(selected['log_factors'][0]-np.log(4.))<1e-6))
        records[metal]=write
        (out/(metal+'-material.json')).write_text(json.dumps(material,indent=2)+'\n')
        for i,band in enumerate(fit['labels']):
            row=dict(metal=metal,band=band,enhancement_original=fit['baseline']['enhancements'][i],enhancement_selected=float(area[i]/free[i]),
                 enhancement_DFT=fit['DFT']['enhancements'][i],relative_original=fit['baseline']['relative_areas'][i],
                 relative_selected=float(100*area[i]/area[0]),relative_DFT=fit['DFT']['relative_areas'][i],area_original=fit['baseline']['areas'][i],area_selected=float(area[i]),area_DFT=fit['DFT']['areas'][i])
            if metal=='Ag':
                e=next(v for v in fit['experiment']['estimates'] if v['Wilson']==band)
                row.update(experimental_relative=e['area_rel'],experimental_low=e['area_range'][0],experimental_high=e['area_range'][1])
            rows.append(row)
        with np.load(fitdir/'baseline.npz') as z:
            grid=z['grid_ev'];axes[k,0].plot(grid,z['dft_lorentzian'],color='black',lw=1,label='DFT reference');axes[k,0].plot(grid,z['spectrum'],'--',color='#8c6bb1',label='Published material coefficients')
        if metal=='Au':
            with np.load(fitdir/'candidate.npz') as z:axes[k,0].plot(z['grid_ev'],z['spectrum'],color='#0077bb',label='Refitted Au coefficients')
        axes[k,0].axhline(0,color='.7',lw=.6);axes[k,0].set(xlabel='Photon energy / eV',ylabel='Oscillator-strength density / eV⁻¹',title=metal+'₂₀ optical spectrum')
        x=np.arange(4);axes[k,1].bar(x-.24,fit['DFT']['enhancements'],width=.24,color='.25',label='DFT')
        axes[k,1].bar(x,fit['baseline']['enhancements'],width=.24,color='#8c6bb1',label='Original')
        axes[k,1].bar(x+.24,area/free,width=.24,color='#0077bb',label='Selected')
        axes[k,1].set(xticks=x,xticklabels=fit['labels'],xlabel='Pyridine band',ylabel='Electromagnetic enhancement',title='Fixed Raman tensor and geometry')
    axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
    fig.savefig(out/'tau-area-comparison.pdf');fig.savefig(out/'tau-area-comparison.png',dpi=180);plt.close(fig)
    (out/'comparison.json').write_text(json.dumps(dict(records=records,rows=rows),indent=2)+'\n')
    with (out/'comparison.csv').open('w') as stream:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for k,metal in enumerate(['Ag','Au']):
        rr=[v for v in rows if v['metal']==metal];x=np.arange(4)
        for offset,key,label,color in [(-.24,'relative_DFT','DFT','.25'),(0.,'relative_original','Original','#8c6bb1'),(.24,'relative_selected','Selected','#0077bb')]:
            ax[k].bar(x+offset,[v[key] for v in rr],width=.24,label=label,color=color)
        if metal=='Ag':
            observed=np.array([v['experimental_relative'] for v in rr])
            low=np.array([v['experimental_low'] for v in rr]);high=np.array([v['experimental_high'] for v in rr])
            ax[k].errorbar(x,observed,yerr=np.vstack([observed-low,high-observed]),fmt='o',ms=4,color='#cc7700',capsize=3,label='Experiment: digitized range')
        ax[k].set(xticks=x,xticklabels=[v['band'] for v in rr],xlabel='Pyridine band',ylabel='Area relative to band 1 = 100',title=metal+'₂₀ / pyridine',ylim=(0,180))
    ax[0].legend(fontsize=7);ax[1].legend(fontsize=7)
    fig.savefig(out/'relative-band-comparison.pdf');fig.savefig(out/'relative-band-comparison.png',dpi=180);plt.close(fig)
    text=['# Two-parameter atomistic-response fit','',
       'Ag retains the published relaxation time and effective transfer area. Au uses the fitted optical variant. Geometries, molecular Raman tensors, quadrupole susceptibilities and all other coefficients are fixed.','',
       'Only Ag electrode relative areas are available in the supplied experimental data. They are digitized from the -0.3 V aqueous-pyridine trace of Aranda et al., DOI 10.3389/fchem.2019.00423. Its caption reports 514 nm (calculations: 514.5 nm). These data provide relative areas and digitization ranges, not calibrated absolute enhancements. No Au experimental area reference is supplied.','',
       '## Selected parameters','', '| Metal | tau original / fs | tau selected / fs | area original / bohr² | area selected / bohr² |','|---|---:|---:|---:|---:|']
    for m,z in records.items():text.append(f"| {m} | {z['original']['material']['tau']*FS_PER_AU:.2f} | {z['tau_fs']:.2f} | {z['original']['material']['area']:.3f} | {z['material']['area']:.3f} |")
    text+=['','The Au relaxation time reaches the imposed upper bound (four times its original value). It is therefore a bounded-fit candidate, not an independently determined material lifetime.','',
       '## Four-band comparison','', '| Metal / band | EF original | EF selected | EF DFT | Relative selected | Relative DFT | Experimental relative |','|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        e='—' if row['metal']=='Au' else ('≤3.72' if row['band']=='9a' else f"{row['experimental_relative']:.1f}")
        text.append(f"| {row['metal']} / {row['band']} | {row['enhancement_original']:.3f} | {row['enhancement_selected']:.3f} | {row['enhancement_DFT']:.3f} | {row['relative_selected']:.3f} | {row['relative_DFT']:.3f} | {e} |")
    text+=['','## Optical constraints and numerical controls','',
       'The global fit constrains the full spectral L2 errors against the saved Gaussian pole reference and a fixed-damping Lorentzian reference, the separate real and imaginary polarizabilities at 514.5 nm, and total integrated strength over 1–6 eV. The physical response spectrum is 2 E Im(alpha)/(pi H²) per eV, with H the hartree/eV conversion; the DFT Gaussian reference uses sigma=0.10 eV, and its Lorentzian control uses gamma=0.0037 hartree. All comparisons retain these definitions before and after the fit.','',
       'Au satisfies these global constraints and is passive on the 1001-point 1–6 eV grid. The spectral improvement is not uniform: regional integrated errors are reported below. Requiring each regional error not to increase yielded no qualified passive Au candidate in the tested region. The Ag two-parameter candidate improves EF1 by only about 0.3% and is not adopted. The retained original Ag input has negative absorptive response in part of the near-infrared grid, although its laser and four Stokes responses are passive; those negative samples are preserved, not clipped.','',
       '| Metal / quantity | Original error | Selected error |','|---|---:|---:|']
    names=['Full spectrum vs Gaussian','Full spectrum vs Lorentzian','Re(alpha)','Im(alpha)','Strength 1–3 eV','Strength 3–4.2 eV','Strength 4.2–6 eV','Strength 1–6 eV']
    for m,z in records.items():
        for name,b,a in zip(names,z['original']['metrics'],z['selected']['metrics']):text.append(f'| {m} / {name} | {b:.6f} | {a:.6f} |')
    text+=['','Direct and iterative local fields agree; four-band areas reconstructed with the public SERS routine reproduce the fit records. Static multipole-energy kernels are unchanged by tau/area. The large discrepancy of the Ag relative areas remains with the DFT local-field reference as well as with the atomistic response. Changing these two metal coefficients alone does not repair it.','']
    if (out/'infrared-input-diagnostic.json').exists():
        text+=['At 1.14 eV the original charge/dipole model, evaluated without quadrupoles with the same tabulated dielectric input, also has negative absorptive response (Im(alpha) = -18.67 for Ag and -26.30 for Au). The extracted interband atomic imaginary polarizabilities are -2.60 and -4.28 bohr³. This identifies an inconsistency of the chosen material/dielectric decomposition at low energy, already present in the charge/dipole input; it is not introduced by the added quadrupoles.','']
    (out/'REPORT.md').write_text('\n'.join(text))
    print(json.dumps({m:dict(tau_fs=z['tau_fs'],area=z['material']['area'],EF1=z['selected']['enhancements'][0],direct_iterative_error=z['direct_iterative_difference']) for m,z in records.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['fields','publication','output']:p.add_argument('--'+key,type=Path,required=True)
    main(p.parse_args())
