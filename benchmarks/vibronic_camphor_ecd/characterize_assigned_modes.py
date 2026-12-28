"""Interpret the exact final ESALC modes used by the camphor line assignments."""
import argparse
import json
from pathlib import Path
import socket
import hashlib
import numpy as np
from matrix_smith import build_vibronic_esalc_chart
from matrix_smith.numerics import _analytic_b_row
from matrix_trinity.vibronic_gaussian import (read_gaussian_vibronic_data,
    align_gaussian_vibronic_data, gaussian_esalc_vibronic_model, gaussian_force_field_in_esalc)
from matrix_trinity.vibronic_workflow import vibronic_json_value
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    a.output.mkdir(parents=True,exist_ok=True)
    left=read_gaussian_vibronic_data(a.root/'S0_opt_freq/S0_opt_freq.fchk')
    right=read_gaussian_vibronic_data(a.root/'LINK_S1/backend_points/eval_00019/point_0019/gauin.fchk')
    prop=read_gaussian_vibronic_data(a.root/'S1_properties_at_S0/S1_properties_at_S0.fchk')
    chart=build_vibronic_esalc_chart(a.root/'ecd/camphor_S0.xyzin')
    model,states=gaussian_esalc_vibronic_model(left,right,chart,herzberg_teller=True,property_data=prop)
    reference=dict(left,coordinates_bohr=np.asarray(chart.reference_coordinates_angstrom)/BOHR_TO_ANGSTROM)
    left=align_gaussian_vibronic_data(left,reference);right=align_gaussian_vibronic_data(right,left)
    _,back,audit=gaussian_force_field_in_esalc(right,chart)
    frequencies,normal_map,_,_=states[1].modes()
    original=np.load(a.root/'ecd/model.npz')
    error=float(np.max(abs(frequencies-original['wf'])))
    if error>1e-8:raise RuntimeError('Reconstructed modes differ from the production final-state ordering')
    cart=back@normal_map;mass=np.repeat(right['masses_amu'],3)
    mw=cart*np.sqrt(mass)[:,None];mw/=np.linalg.norm(mw,axis=0)
    xyz=right['coordinates_bohr']*BOHR_TO_ANGSTROM
    symbols=(a.root/'inputs/camphor_SS.xyz').read_text().splitlines()[2:]
    symbols=[line.split()[0] for line in symbols if line.strip()]
    rows=[];primitives=[]
    for primitive in chart.primitives:
        if primitive.function not in {'R','A','D','IMPD','U'}:continue
        row=np.asarray(_analytic_b_row(primitive,xyz)).ravel()/np.sqrt(mass)
        norm=np.linalg.norm(row)
        if norm<1e-12:continue
        rows.append(row/norm);primitives.append(primitive)
    overlaps=np.asarray(rows)@mw
    bonds=[p.atoms for p in chart.primitives if p.function=='R']
    graph={i:set() for i in range(1,len(symbols)+1)}
    for i,j in bonds:graph[i].add(j);graph[j].add(i)
    methyls=[(i,sorted(graph[i])) for i in graph if symbols[i-1]=='C'
        and sum(symbols[j-1]=='H' for j in graph[i])==3]
    rotors=[]
    for center,neighbors in methyls:
        anchor=next(j for j in neighbors if symbols[j-1]!='H')
        axis=xyz[center-1]-xyz[anchor-1];axis/=np.linalg.norm(axis)
        generator=np.zeros_like(xyz)
        for j in neighbors:
            if symbols[j-1]=='H':generator[j-1]=np.cross(axis,xyz[j-1]-xyz[center-1])
        weighted=(generator*np.sqrt(right['masses_amu'])[:,None]).ravel();weighted/=np.linalg.norm(weighted)
        rotors.append((center,anchor,neighbors,weighted@mw))
    selected=[1,2,9,15];records=[]
    for number in selected:
        mode=number-1;participation=np.sum(mw[:,mode].reshape(-1,3)**2,axis=1)
        top=np.argsort(-abs(overlaps[:,mode]),kind='stable')[:16]
        records.append(dict(mode=number,frequency_cm=float(frequencies[mode]),
            methyl_rotor_projections=[dict(center=center,anchor=anchor,atoms=neighbors,cosine=float(values[mode]),
                squared_cosine=float(values[mode]**2)) for center,anchor,neighbors,values in rotors],
            top_atomic_kinetic_fractions=[dict(atom=int(i+1),symbol=symbols[i],fraction=float(participation[i]))
                for i in np.argsort(-participation)[:12]],
            primitive_direction_projections=[dict(identifier=primitives[i].identifier,function=primitives[i].function,
                family=primitives[i].family,atoms=primitives[i].atoms,
                cosine=float(overlaps[i,mode]),squared_cosine=float(overlaps[i,mode]**2)) for i in top]))
        displacement=cart[:,mode].reshape(-1,3).copy();displacement*=.25/np.max(np.linalg.norm(displacement,axis=1))
        frames=[]
        for phase in np.sin(np.linspace(0,2*np.pi,21)[:-1]):
            x=xyz+phase*displacement
            frames.extend([str(len(x)),f'S1 mode {number}; {frequencies[mode]:.6f} cm-1; arbitrary visualization amplitude'])
            frames.extend(f'{symbol} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}' for symbol,v in zip(symbols,x))
        (a.output/f'mode-{number}.xyz').write_text('\n'.join(frames)+'\n')
    np.savez_compressed(a.output/'modes.npz',frequencies_cm=frequencies,
        cartesian_vectors=cart,mass_weighted_vectors=mw,coordinates_angstrom=xyz,masses_amu=right['masses_amu'])
    report=dict(schema='sati.camphor.assigned_mode_character.v1',host=socket.getfqdn(),
        production_frequency_maximum_error_cm=error,final_state='S1',selected_modes=records,
        mass_weighted_mode_orthogonality_error=float(np.max(abs(mw.T@mw-np.eye(len(frequencies))))),
        atomic_symbols=symbols,bonds_one_based=bonds,
        source_fchk_sha256=right['sha256'],chart_sha256=hashlib.sha256((a.root/'ecd/camphor_S0.xyzin').read_bytes()).hexdigest(),
        interpretation='Primitive scores are squared cosines of mass-weighted primitive gradients and normal motions; not a PED or additive family percentages.',
        atomic_participation='Normalized mass-weighted Cartesian displacement squared, summed over each atom.',
        mode_sign_is_arbitrary=True,source_audit=audit,new_electronic_jobs=0)
    (a.output/'result.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    print(json.dumps(vibronic_json_value(report),indent=2),flush=True)


if __name__=='__main__':main()
