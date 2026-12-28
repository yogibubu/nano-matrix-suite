"""Variational low anchors from acquired fields, without reference-PES fitting.

Only the local Cartesian/native quartic files and geometry define the models.
The independent original-PES spectrum is read after producing their anchors.
All production numerical operations require the verified Oracle host.
"""
from pathlib import Path
import argparse
import itertools
import json
import socket
import time
import hashlib

from validate_coupled_pes_tail import setup,source,product_operator,save


def produce(args):
    import numpy as np
    from scipy.sparse.linalg import eigsh
    from scipy.special import eval_hermite,factorial
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    geometry,_,identity=source(args,potential=False)
    fields={name:json.loads((args.acquired/(name+'_local_field.json' if name=='cartesian'
        else 'local_field.json')).read_text()) for name in ('cartesian','internal')}
    from refit_stationary_zaff_hierarchy import stationary_inputs,stationary_geometry
    from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
    source_path,definition,atoms,mass,_=stationary_inputs(args.source_job/'inputs','H_NH3','TS')
    raw=dict(np.load(source_path))
    realization,kernel=stationary_geometry(raw,definition,atoms,mass,args.job,transition_state=True)
    full_file=args.job/'full_native_field.npz'
    if full_file.exists():
        archived=np.load(full_file)
        full=NativeCoordinateQuartic(archived['quadratic'],archived['cubic'],archived['quartic'])
    else:
        full=NativeCoordinateQuartic.from_geometry_realization(raw['hessian'],raw['cubic'],raw['quartic'],
            kernel,realization)
        np.savez_compressed(full_file,quadratic=full.quadratic,cubic=full.cubic,quartic=full.quartic)
    fields['full_internal']=fields['internal']
    controls=[(5.,32),(5.,40),(6.,40),(6.,48)]
    save(args.job/'plan.json',dict(host=socket.getfqdn(),identity=identity,
        new_electronic_points=0,new_IRC_points=0,new_derivative_observations=0,
        input='previously acquired local two-mode force field and native geometry',
        potential_source_access='disabled during model construction',
        protocol_id='dvr-sparse-analytic-fit.v1',source_function='acquired quartic in fixed native coordinates',
        controls=[dict(half_width=r,basis_per_axis=n,quadrature_per_axis=2*n+8) for r,n in controls],
        low_root_count=6,low_anchor_assignment='maximum harmonic overlap; no reference root used',
        numerical_tolerance_cm=.1,anchor_disagreement_threshold_cm=10.))
    labels=np.array([(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)])
    for r,n in controls:
        rule=sine_product_quadrature([[-r,r]],[n],[2*n+8])
        axis=rule['points'][:,0];B=rule['values'];D=-rule['momenta'][:,0,:].imag
        points=np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1)
        native_file=args.job/f'native_geometry_R{r:g}_N{n}.npz'
        if native_file.exists() and 'full_coordinates' in np.load(native_file):
            archived=np.load(native_file);native=archived['coordinates'];full_coordinates=archived['full_coordinates']
        else:
            maps=[geometry.native_map(q) for q in points.reshape(-1,2)]
            native=np.array([p[0] for p in maps]).reshape(points.shape)
            full_coordinates=np.array([kernel.value(p[2])[0] for p in maps]).reshape(points.shape[:2]+(len(raw['hessian']),))
            np.savez_compressed(native_file,coordinates=native,full_coordinates=full_coordinates)
        ho=np.asarray([eval_hermite(k,axis)*np.exp(-axis**2/2)*np.pi**(-.25)/np.sqrt(2**k*factorial(k))
                       *np.sqrt(rule['weights']) for k in range(3)])
        projections=B.T@ho.T
        for name,f in fields.items():
            path=args.job/f'{name}_R{r:g}_N{n}.npz'
            if path.exists():print('RESUMED',path.name,flush=True);continue
            started=time.monotonic();q=native if name=='internal' else points
            w=np.array(f['frequencies_cm']);c=np.array(f['cubic_cm']);d=np.array(f['quartic_cm'])
            if name=='full_internal':
                u=full_coordinates
                V=np.einsum('ij,...i,...j->...',full.quadratic,u,u)/2
                V+=np.einsum('ijk,...i,...j,...k->...',full.cubic,u,u,u)/6
                V+=np.einsum('ijkl,...i,...j,...k,...l->...',full.quartic,u,u,u,u)/24
            else:
                V=.5*np.einsum('...i,i,...i->...',q,w,q)+np.einsum('ijk,...i,...j,...k->...',c,q,q,q)/6
                V+=np.einsum('ijkl,...i,...j,...k,...l->...',d,q,q,q,q)/24
            G=np.broadcast_to(np.diag(w),V.shape+(2,2))
            H=product_operator(B,D,V,G)
            ev,U=eigsh(H,k=6,which='SA',tol=1e-11,v0=np.ones(n*n))
            order=np.argsort(ev);ev=ev[order];U=U[:,order]
            overlaps=np.asarray([np.outer(projections[:,i],projections[:,j]).ravel()@U for i,j in labels])**2
            np.savez_compressed(path,energies_cm=ev,excitation_cm=ev-ev[0],overlap_squared=overlaps,
                labels=labels,minimum_potential_cm=V.min())
            print('ANCHORS',path.name,ev-ev[0],'minimum potential',V.min(),
                'seconds',time.monotonic()-started,flush=True)


def report(args):
    import numpy as np
    from matrix_trinity.spectral_anchors import variational_spectral_anchors,replace_spectral_anchor_block
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_trinity.spectral_tail import (matched_diagonal_quartic,anchor_mode_spectra,
        spectral_matched_energies,spectral_matched_tail_factors)
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_dvr.regularized_modes import regularized_mode_levels
    reference_all=np.load(args.acquired/'R6_N48.npz')['excitation_cm'];reference=reference_all[:6]
    perturbative=json.loads((args.acquired/'local_field.json').read_text())
    nu=np.array(perturbative['fundamentals_cm']);x=np.array(perturbative['x_matrix_cm'])
    labels=np.array([(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)])
    hdc=labels@nu+(labels*(labels-1))@np.diag(x)+labels[:,0]*labels[:,1]*x[0,1]
    original_model=HDCPolynomialEnergy(0.,nu,x)
    T=np.array([200.,250.,300.,400.,500.,600.,800.,1000.]);beta=1.4387768775039338/T
    Qref=np.exp(-beta[:,None]*reference_all).sum(axis=1)
    rows={}
    for name in ('cartesian','internal','full_internal'):
        spectra=[np.load(args.job/f'{name}_R{r:g}_N{n}.npz') for r,n in ((5.,32),(5.,40),(6.,40),(6.,48))]
        high=spectra[-1];ev=high['excitation_cm'];overlap=high['overlap_squared']
        box_change=max(abs(ev-spectra[1]['excitation_cm']))
        basis_change=max(abs(ev-spectra[2]['excitation_cm']))
        try:
            anchors=variational_spectral_anchors(high['energies_cm'],labels,overlap,
                source_identifier='acquired-quartic:'+name,maximum_level_change_cm=max(box_change,basis_change))
        except ValueError as exc:
            rows[name]=dict(admissible=False,reason=str(exc),excitation_cm=ev,
                reference_errors_cm=ev-reference,maximum_box_change_cm=box_change,
                maximum_basis_change_cm=basis_change)
            continue
        order=anchors['assigned_root_indices']
        discrepancy=max(abs(ev[order]-hdc))
        model=(replace_spectral_anchor_block(original_model,[0,1],anchors['model'])
               if discrepancy>10. else original_model)
        rows[name]=dict(admissible=True,excitation_cm=ev,reference_errors_cm=ev-reference,
            assignment_indices=order,assignment_squared_overlaps=overlap[np.arange(6),order],
            maximum_box_change_cm=box_change,maximum_basis_change_cm=basis_change,
            maximum_HDC_anchor_change_cm=discrepancy,
            anchor_replacement_triggered=bool(discrepancy>10.),
            fundamentals_cm=model.fundamentals_cm,x_matrix_cm=model.x_matrix_cm)
        field=perturbative;ii=np.arange(2)
        w=np.array(field['frequencies_cm']);f3=np.array(field['cubic_cm'])[ii,ii,ii]
        f4=np.array(field['quartic_cm'])[ii,ii,ii,ii]
        g1=np.array(field['metric_first_cm'])[ii,ii,ii];g2=np.array(field['metric_second_cm'])[ii,ii,ii,ii]
        matching=matched_diagonal_quartic(w,f3,f4,g1,g2,np.diag(model.x_matrix_cm))
        partition=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=2)
        states=np.asarray(list(itertools.product(range(65),repeat=2)),int)
        controls=[]
        for radius in (2.5,3.):
            raw_levels=[]
            for i in range(2):
                quartic=matching['effective_quartic_cm'][i]
                margin=w[i]-3*f3[i]**2/(8*quartic) if quartic>0 else -1.
                spectrum=regularized_mode_levels(float(w[i]),float(f3[i]),float(quartic),max_quanta=64,
                    grid_points=400,half_width=18.,model='quartic-single-well' if margin>0 else 'protected-gaussian',
                    damping_radius=radius,wall_height_cm=0.,metric_first_cm=float(g1[i]),
                    metric_second_cm=float(g2[i]),metric_damping_radius=radius)
                raw_levels.append(spectrum['excitation_levels_cm'])
            L=anchor_mode_spectra(np.asarray(raw_levels),model.fundamentals_cm,np.diag(model.x_matrix_cm))['levels_cm']
            energies=spectral_matched_energies(model,states,partition,L,
                coupled_pair=(0,1) if model.x_matrix_cm[0,1]>=0 else None)
            Q=np.exp(-beta[:,None]*energies).sum(axis=1)
            tails=spectral_matched_tail_factors(model,partition,L,inverse_temperatures=beta,
                coupled_pair=(0,1) if model.x_matrix_cm[0,1]>=0 else None)
            finite=np.exp(-beta[:,None]*model.energies(labels)).sum(axis=1)
            boundary=model.energies(partition['tail_anchor_states'])
            owner_Q=finite+np.sum(np.exp(-beta[None,:]*boundary[:,None])*tails['residual_products'],axis=0)
            discrepancy_Q=max(abs(Q/owner_Q-1))
            if discrepancy_Q>1e-8:raise ValueError('shared cone sum and direct occupation enumeration disagree')
            controls.append(dict(radius=radius,partition=Q,relative_partition_error=Q/Qref-1,
                relative_common_transmission_flux_error=Q/Qref-1,
                shared_cones_enumeration_maximum_relative_difference=discrepancy_Q,
                maximum_spectral_table_remainder=tails['maximum_relative_table_completion'],
                low_manifold_partition=np.exp(-beta[:,None]*ev).sum(axis=1)))
        rows[name]['spectral_controls']=controls
    old=json.loads((args.acquired/'results.json').read_text())
    old_hdc=next(row for row in old['spectral_models'] if row['radius']==3.)
    result=dict(reference_excitation_cm=reference,temperatures_K=T,models=rows,
        reference_levels_used_for_model_construction=0,
        original_HDC_partition_error=old_hdc['partition_relative_error'],
        numerical_convergence_tolerance_cm=.1,
        absolute_vacuum_energy_replaced=False,full_molecular_rates_replaced=False,
        scope='conditional two-mode anchors and common-transmission canonical flux; acquired field, no global PES in construction')
    selected=rows['full_internal']
    if not selected['admissible']:raise ValueError('full internal anchor model is not admissible')
    current=np.asarray(selected['spectral_controls'][1]['relative_partition_error'])
    old_error=np.asarray(old_hdc['partition_relative_error'])
    result['absolute_error_reduction_fraction']=1-abs(current)/abs(old_error)
    result['relative_flux_change_from_HDC']=(1+current)/(1+old_error)-1
    result['source_sha256']={str(p.resolve().relative_to(args.job.resolve())):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),args.job/'validate_coupled_pes_tail.py',args.job/'full_native_field.npz',
                  *sorted((args.job/'owner').glob('*/*.py'))]}
    result['input_sha256']={str(args.acquired/name):hashlib.sha256((args.acquired/name).read_bytes()).hexdigest()
        for name in ('local_field.json','cartesian_local_field.json','R6_N48.npz')}
    save(args.job/'anchor_comparison.json',result)
    import csv
    cart=rows['cartesian']
    with (args.job/'kinetic_sensitivity.csv').open('w') as output:
        writer=csv.writer(output,lineterminator='\n')
        writer.writerow(['T_K','HDC_error_percent','Cartesian_variational_error_percent',
            'full_internal_error_percent','full_internal_R2p5_error_percent','absolute_error_reduction_percent'])
        for j,t in enumerate(T):
            writer.writerow([t,100*old_error[j],100*cart['spectral_controls'][1]['relative_partition_error'][j],
                100*current[j],100*selected['spectral_controls'][0]['relative_partition_error'][j],
                100*result['absolute_error_reduction_fraction'][j]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained')
    rank=np.arange(1,6)
    axes[0].plot(rank,(np.sort(hdc)-reference)[1:],'o-',ms=4,color='#9a6541',label='HDCPT2')
    axes[0].plot(rank,np.asarray(rows['cartesian']['reference_errors_cm'])[1:],'s--',ms=4,color='#537897',label='Cartesian quartic, variational')
    axes[0].plot(rank,np.asarray(selected['reference_errors_cm'])[1:],'D-',ms=4,color='#007f86',label='Full internal field, variational')
    axes[0].axhline(0,color='.5',lw=.7)
    axes[0].set(xlabel='Low excited-state index',ylabel='Excitation error / cm$^{-1}$',title='(a) Anchors from acquired fields',xticks=rank)
    axes[0].legend(fontsize=7,frameon=False)
    axes[1].plot(T,100*old_error,'o-',ms=3,color='#9a6541',label='HDCPT2 anchors')
    axes[1].plot(T,100*np.asarray(cart['spectral_controls'][1]['relative_partition_error']),'s--',ms=3,color='#537897',label='Cartesian variational anchors')
    axes[1].plot(T,100*current,'D-',ms=3,color='#007f86',label='Full internal variational anchors')
    shade=np.array([r['relative_partition_error'] for r in selected['spectral_controls']])*100
    axes[1].fill_between(T,shade.min(axis=0),shade.max(axis=0),color='#007f86',alpha=.2)
    axes[1].axhline(0,color='.5',lw=.7)
    axes[1].set(xlabel='Temperature / K',ylabel='Common-transmission flux error / %',title='(b) Same independent PES reference')
    axes[1].legend(fontsize=7,frameon=False)
    fig.savefig(args.job/'variational_anchors.pdf');fig.savefig(args.job/'variational_anchors.png',dpi=190)
    plt.close(fig)
    for name,row in rows.items():print('COMPARISON',name,row,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--source-job',type=Path,required=True)
    parser.add_argument('--acquired',type=Path,required=True)
    parser.add_argument('stage',choices=['produce','report'])
    args=parser.parse_args();setup(args)
    globals()[args.stage](args)
