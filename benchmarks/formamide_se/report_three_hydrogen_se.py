"""Audit planar SE fits, geometry changes and their numerical model scope."""
from pathlib import Path
import json,os
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save
from matrix_smith.ring_path import shortest_periodic_delta


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical reporting only')
    data=json.loads((ROOT/'joint_geometry_spectrum/input.json').read_text());nerd=np.array(data['reference_A'])
    destination=ROOT/os.environ.get('FAM_SE_REPORT_OUT','DVR_three_H/adiabatic_3D')
    destination.mkdir(parents=True,exist_ok=True)
    reports={};missing=[]
    tags=os.environ.get('FAM_REPORT_FIT_TAGS','DVR2D_VAD_planar_control,DVR3D_VAD_planar_coarse').split(',')
    for tag in tags:
        folder=ROOT/'full_geometry_refinement_fits'/tag/'fixed_hyperfine'
        if not (folder/'summary.json').exists():missing.append(tag);continue
        summary=json.loads((folder/'summary.json').read_text());result=json.loads((folder/'result.json').read_text())
        geometry=np.array(result['physical_parameterization']['coordinates_angstrom'])
        # Unweighted proper rigid alignment, with atom identities retained.
        a=geometry-geometry.mean(0);b=nerd-nerd.mean(0)
        left,_,right=np.linalg.svd(a.T@b);rotation=left@np.diag([1,1,np.linalg.det(left@right)])@right
        difference=a@rotation-b
        normal=np.cross(geometry[1]-geometry[0],geometry[2]-geometry[0]);normal/=np.linalg.norm(normal)
        plane_distance=(geometry-geometry[0])@normal
        values=[]
        for row in summary['geometry_parameters']:
            v=dict(row);final=v.pop('NH2_predicates');v['SE']=final
            if v['kind']=='dihedral':v['delta_from_NERD']=shortest_periodic_delta(final,v['NERD'],period=360.)
            values.append(v)
        provenance=result['physical_parameterization'].get('provenance',{})
        reports[tag]=dict(success=summary['success'],RMS_all_lines_MHz=summary['RMS_MHz'],parent_RMS_MHz=summary['parent_RMS_MHz'],
            system_weight_multipliers=provenance.get('system_weight_multipliers',{}),
            bond_predicate_sigma_A=provenance.get('bond_predicate_sigma_A',.002),
            angle_predicate_sigma_degree=provenance.get('angle_predicate_sigma_degree',.3),
            hard_bond_limit_A=provenance.get('maximum_distance_change_A'),
            hard_angle_limit_degree=provenance.get('maximum_valence_angle_change_degree'),
            tensor_numerical_qualification=provenance.get('tensor_numerical_qualification'),
            per_isotope_RMS_MHz=summary['per_isotope_RMS_MHz'],parent_ABC_residual_MHz=summary['parent_ABC_residual_MHz'],
            free_native_ESALC_I_coordinates=summary['variables'],data_rank=summary['data_rank'],
            maximum_distance_from_heavy_atom_plane_A=float(np.max(abs(plane_distance))),
            proper_aligned_all_atom_RMSD_NERD_to_SE_A=float(np.sqrt(np.mean(np.sum(difference*difference,axis=1)))),
            proper_aligned_heavy_atom_RMSD_same_pose_A=float(np.sqrt(np.mean(np.sum(difference[:3]*difference[:3],axis=1)))),
            maximum_bond_deviation_A=max(abs(v['delta_from_NERD']) for v in values if v['kind']=='bond'),
            maximum_valence_angle_deviation_degree=max(abs(v['delta_from_NERD']) for v in values if v['kind']=='angle'),
            geometry_parameters=values,minimum_constraint_slack=summary['minimum_constraint_slack'],
            exact_predicates=result['physical_parameterization'].get('exact_predicates'),
            uncertainty_status=result.get('uncertainty_status'),
            uncertainty_caveat='Physical SE errors not assigned: formal curvature omits fixed QM correction uncertainty, and objective priorities are not new experimental information. Constraint activity is reported explicitly.',
            source=str(folder),final_numerical_status='Provisional single coarse DVR grid' if tag.endswith('_coarse') else 'See tensor source qualification')
        if summary['variables']!=9 or max(abs(plane_distance))>1e-7:
            raise ValueError('The requested exactly planar equilibrium fit was not obtained')
    numerical_path=BASE/'adiabatic_3D/isotopes/hybrid_assembly.json'
    numerical=None
    if numerical_path.exists():
        assembly=json.loads(numerical_path.read_text())
        numerical=dict(passed_original_gate=assembly['numerical_controls_passed'],original_gate_MHz=assembly['numerical_threshold_MHz'],
            rows={label:{k:row[k] for k in ('maximum_mesh_extrapolation_change_MHz','maximum_domain_change_MHz','maximum_state80_to120_change_MHz')} for label,row in assembly['rows'].items()},
            scope='Observed numerical changes, not physical uncertainty bounds or statistical standard deviations')
    save(destination/'SE_comparison.json',dict(fits=reports,missing=missing,numerical_controls=numerical,
        equilibrium_structure='Planar NERD reference; exact planar equilibrium fit',
        vibrational_model='Three independent odd coordinates for dynamic NH2/HCO motion; not a pyramidal equilibrium geometry',
        statistical_errors='No physical SE standard uncertainties assigned from bound-limited curvature or model differences',new_QM_jobs=0))
    preferred=os.environ.get('FAM_SELECTED_FIT_TAG','DVR3D_VAD_planar_relaxed_w100')
    if preferred in reports:
        if numerical is None:raise ValueError('Final isotope assembly is required for the selected SE export')
        selected=reports[preferred]
        parent_weight=selected['system_weight_multipliers'].get('parent',1)
        delta={label:row['hybrid_DeltaVib_MHz'] for label,row in assembly['rows'].items()}
        save(destination/'selected_result.json',dict(configuration=preferred,result=selected,
            DeltaVib_MHz=delta,numerical_controls=numerical,
            model='Three active odd modes; nine-mode analytic mean response and isotope ZPE; fixed-origin paired mixed-rotation replacement; full isotope VPT2 field retained',
            protocol_id='dvr-sparse-analytic-fit.v1',new_QM_jobs=0))
        text=['FAM: planar semiexperimental equilibrium structure',
            'NERD reference; 9 free native ORACLE/SMITH ESALC-I coordinates.',
            f"Predicates: {selected['bond_predicate_sigma_A']} A, {selected['angle_predicate_sigma_degree']} degree. Hard limits: {selected['hard_bond_limit_A']} A, {selected['hard_angle_limit_degree']} degree. Parent objective weight multiplier: {parent_weight}.",
            f"RMS all lines: {selected['RMS_all_lines_MHz']:.9f} MHz",
            f"RMS parent: {selected['parent_RMS_MHz']:.9f} MHz",
            'Parent A/B/C residuals (kHz): '+', '.join(f'{v*1000:+.4f}' for v in selected['parent_ABC_residual_MHz']),
            f"NERD-to-SE proper aligned all-atom RMSD: {selected['proper_aligned_all_atom_RMSD_NERD_to_SE_A']:.9f} A",'',
            'Parameter          NERD             SE           SE-NERD       Unit']
        for row in selected['geometry_parameters']:
            text.append(f"{row['label']:14s} {row['NERD']:14.8f} {row['SE']:14.8f} {row['delta_from_NERD']:+14.8f} {row['unit']}")
        text += ['',selected['uncertainty_caveat'],'','Isotope DeltaVib A/B/C (MHz)']
        text += [f"{label:8s} "+' '.join(f'{v:15.8f}' for v in values) for label,values in delta.items()]
        text += ['',f"Original 10 kHz numerical gate passed by all isotopes: {numerical['passed_original_gate']}",
            f"Maximum observed numerical control change: {1000*max(max(row.values()) for row in numerical['rows'].values()):.4f} kHz (original target: 10 kHz)",
            'Observed mesh/domain/state variations are in selected_result.json; they are not physical SE error bars.',
            'No new QM calculations.']
        (destination/'selected_geometry.txt').write_text('\n'.join(text)+'\n')
        raw=json.loads((Path(selected['source'])/'result.json').read_text())
        coordinates=raw['physical_parameterization']['coordinates_angstrom']
        xyz=[str(len(coordinates)),f"FAM planar SE; 3 LAM; NERD predicates {selected['bond_predicate_sigma_A']} A / {selected['angle_predicate_sigma_degree']} deg; parent weight x{parent_weight}"]
        xyz += [f'{atom:2s} '+ ' '.join(f'{v:.12f}' for v in point) for atom,point in zip(data['atoms'],coordinates)]
        (destination/'selected_SE.xyz').write_text('\n'.join(xyz)+'\n')
    print(json.dumps({tag:{k:v for k,v in r.items() if k not in ('geometry_parameters','exact_predicates')} for tag,r in reports.items()},indent=2))


if __name__=='__main__':main()
