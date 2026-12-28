"""Oracle-only checks of organic coordinate charts and comparison metrics.

Reuse the registered electronic fields. This driver acquires no QM points and
does not infer an anharmonic torsional surface from two local Hessians.
"""
from pathlib import Path
import argparse
import json
import socket
import time
import numpy as np
from matrix_smith import build_vibronic_esalc_chart, build_vibronic_valence_chart, build_gic_b_matrix
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, align_gaussian_vibronic_data, gaussian_esalc_vibronic_model
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState, harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_native import write_native_harmonic_input, execute_prepared_native_harmonic
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_workflow import vibronic_json_value
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
from scipy.linalg import null_space


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--executable',type=Path,required=True)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(parents=True,exist_ok=True)
    inputs=a.root/'inputs';fields=inputs/'inputs'
    left=read_gaussian_vibronic_data(next(fields.glob('p-terphenyl*S0-f.fchk')))
    right=align_gaussian_vibronic_data(read_gaussian_vibronic_data(next(fields.glob('p-terphenyl*S1-f.fchk'))),left)
    prop=align_gaussian_vibronic_data(read_gaussian_vibronic_data(next(fields.glob('p-terphenyl*S1FC-f.fchk'))),left)
    charts={'ESALC-I':build_vibronic_esalc_chart(inputs/'p-terphenyl.xyzin'),
            'delocalized-valence':build_vibronic_valence_chart(inputs/'p-terphenyl.xyzin')}
    models={};rows={}
    for name,chart in charts.items():
        model,_=gaussian_esalc_vibronic_model(left,right,chart,herzberg_teller=False,property_data=prop)
        models[name]=model
        atom_counts=[];family_counts=[]
        primitives={p.identifier:p for p in chart.primitives}
        for g in chart.gics:
            terms=g.coefficients or ((g.primitive_id,1.),)
            active=[primitives[key] for key,c in terms if abs(c)>1e-8]
            atom_counts.append(len({atom for primitive in active for atom in primitive.atoms}))
            family_counts.append(len({primitive.family for primitive in active}))
        rows[name]={'mean_atom_support':float(np.mean(atom_counts)),
                    'maximum_atom_support':max(atom_counts),
                    'mean_primitive_families':float(np.mean(family_counts))}
    # Explicit rectilinear comparator: the initial Eckart vibrational tangent
    # is kept fixed at both geometries. Its mass metric is constant, and its
    # coordinate curvature is identically zero. This is a distinct finite-
    # displacement local model, not a rebasing of the internal chart.
    chart=charts['ESALC-I']
    b=np.asarray(build_gic_b_matrix(chart,coordinates_angstrom=left['coordinates_bohr']*BOHR_TO_ANGSTROM).rows)*BOHR_TO_ANGSTROM
    masses=np.repeat(left['masses_amu'],3)
    _,_,vt=np.linalg.svd(b/np.sqrt(masses)[None,:],full_matrices=False)
    back=vt.T/np.sqrt(masses)[:,None]
    states=[]
    for d in (left,right):
        states.append(ESALCHarmonicState(back.T@d['hessian_hartree_per_bohr2']@back,np.eye(len(b)),
            vt@(np.sqrt(masses)*d['coordinates_bohr'].ravel()),'fixed-initial-Eckart-tangent',
            back.T@d['gradient_hartree_per_bohr']))
    models['fixed-Cartesian']=harmonic_vibronic_from_esalc(*states,
        electronic_gap_cm=(right['energy_hartree']-left['energy_hartree'])*CM_PER_HARTREE,
        transition_dipole_au=prop['electronic']['transition_dipole_au'],pes_model='local')
    rows['fixed-Cartesian']={'definition':'constant initial Eckart tangent, constant metric, zero coordinate curvature'}
    cart=[]
    for d in (left,right):
        xyz=d['coordinates_bohr'];centered=xyz-np.average(xyz,axis=0,weights=d['masses_amu'])
        rigid=np.column_stack([np.tile(axis,(len(xyz),1)).ravel()*np.sqrt(masses) for axis in np.eye(3)]+
            [np.cross(np.tile(axis,(len(xyz),1)),centered).ravel()*np.sqrt(masses) for axis in np.eye(3)])
        tangent=null_space(rigid.T)
        hmw=d['hessian_hartree_per_bohr2']/np.sqrt(masses)[:,None]/np.sqrt(masses)[None,:]
        eigen,rotation=np.linalg.eigh(tangent.T@hmw@tangent)
        if np.any(eigen<=0):raise ValueError('Stable state-specific Cartesian modes required')
        modes=tangent@rotation;force=np.diag(eigen);back=modes/np.sqrt(masses)[:,None]
        gradient=back.T@d['gradient_hartree_per_bohr'];relax=np.linalg.solve(force,gradient)
        cart.append((np.sqrt(eigen)*HESSIAN_EIGENVALUE_TO_CM,modes,
            xyz.ravel()-back@relax,-.5*gradient@relax))
    wi,ui,xi,ei=cart[0];wf,uf,xf,ef=cart[1]
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    scale=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE)
    models['Cartesian-Eckart']=HarmonicVibronicModel(wi,wf,uf.T@ui,
        np.sqrt(wf)*(uf.T@(np.sqrt(masses)*(xi-xf)))/scale,
        (right['energy_hartree']-left['energy_hartree']+ef-ei)*CM_PER_HARTREE,
        prop['electronic']['transition_dipole_au'],np.zeros((3,len(wi))))
    rows['Cartesian-Eckart']={'definition':'state-specific vibrational tangents after proper mass-weighted Eckart alignment; translation and rotation projected separately at both geometries'}
    for name,model in models.items():
        model.provenance.update(vibronic_json_value(model.provenance))
        record=a.output/(name+'.json')
        if record.exists():rows[name]=json.loads(record.read_text());continue
        started=time.perf_counter()
        result=harmonic_vibronic_ti(model,operator='FC',selection='adaptive',backend='cpp',
            native_executable=a.executable,workers=1,recurrence_workers=1,
            target_fraction=.999999,maximum_states=100000,maximum_transitions=100000,
            maximum_integrals=2000000,selection_batch_size=4096,line_format='columns')
        diagnostics=vibronic_json_value(result['diagnostics'])
        row=rows[name]|{'selector_wall_seconds':time.perf_counter()-started,'diagnostics':diagnostics}
        columns=result['line_columns'];np.savez_compressed(a.output/(name+'-lines.npz'),**columns)
        model.provenance.update(vibronic_json_value(model.provenance))
        path=a.output/(name+'.dat')
        write_native_harmonic_input(model,path,method='TD',operator='FC',temperature_K=0.,
            time_step_fs=.25,time_points=4097,gaussian_sigma_cm=100.,
            lower_cm=14000.,upper_cm=52000.,grain_cm=2.)
        row['TD']=execute_prepared_native_harmonic(path,a.output/name,executable=a.executable,blas_threads=1)
        record.write_text(json.dumps(vibronic_json_value(row),indent=2)+'\n');rows[name]=row
        print(name,json.dumps(diagnostics),flush=True)
    reference=np.loadtxt(a.output/'ESALC-I-spectrum.tsv',skiprows=1)
    for name in models:
        profile=np.loadtxt(a.output/(name+'-spectrum.tsv'),skiprows=1)
        rows[name]['profile_peak_difference_vs_ESALC']=float(np.max(abs(profile[:,1]-reference[:,1]))/max(reference[:,1]))
    # Audit all existing anchors before proposing a finite periodic fit.
    anchors=[]
    for path in sorted(fields.glob('p-terphenyl*.fchk')):
        d=read_gaussian_vibronic_data(path)
        anchors.append({'file':path.name,'sha256':d['sha256'],'energy_hartree':d['energy_hartree'],
            'geometry_bohr':d['coordinates_bohr'].tolist(),'gradient_norm':float(np.linalg.norm(d['gradient_hartree_per_bohr']))})
    report={'host':socket.getfqdn(),'operator':'FC','temperature_K':0.,'transition_budget':100000,
        'new_electronic_jobs':0,'coordinate_comparison':rows,'available_torsional_anchors':anchors}
    (a.output/'report.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')


if __name__=='__main__':main()
