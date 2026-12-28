"""Draw actual frozen atomic pivots, electronic seeds and native contact cells.

No potential or flux is evaluated. Coordinates and contacts are read from the
same ORACLE/SMITH records used to prepare the electronic acquisition.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from two_molecular_reactions import host_identity
from matrix_chem import read_oracle_sonic_contract, read_molecular_symmetry
from matrix_smith import read_gic_definition_from_xyzin
from matrix_oracle import reaction_contacts_from_request
from matrix_kinetics import compile_oracle_smith_surfaces


def draw(case_path, root, output):
    host_identity()
    case = json.loads(case_path.read_text())
    record = json.loads((root/'construction.json').read_text())
    coordinate = root/'complex.xyzin'
    oracle = read_oracle_sonic_contract(coordinate)
    smith = read_gic_definition_from_xyzin(coordinate)
    binding = compile_oracle_smith_surfaces(oracle, smith, record['masses_amu'], [4.],
        reaction_contacts=reaction_contacts_from_request(oracle, record['reaction_intent']),
        coordinate_source=coordinate, symmetry_operations=read_molecular_symmetry(coordinate).operations)
    xyz = np.array(smith.reference_coordinates_angstrom)
    groups = [np.array(g)-1 for g in binding.fragment_atoms]
    contacts = sorted(record['attachment_records'], key=lambda x:x['facet_index'])
    pairs = []
    for c in contacts:
        if any(e['kind'] != 'ATOM' for e in c['endpoints']):
            raise ValueError('this renderer requires atomic attachment records')
        a, b = [int(e['identifier'])-1 for e in c['endpoints']]
        if a in groups[1]: a, b = b, a
        pairs.append((a, b))
    if len(set(b for a, b in pairs)) != 1 or len(pairs) < 2:
        raise ValueError('one shared attacking endpoint and multiple target centers required')
    target_atoms = [a for a, b in pairs]
    probe = pairs[0][1]
    # A plotting frame in the target molecular plane; it changes no geometry.
    origin = xyz[target_atoms].mean(axis=0)
    u = xyz[target_atoms[1]]-xyz[target_atoms[0]]; u /= np.linalg.norm(u)
    trial = xyz[groups[0]]-origin
    perp = trial-np.outer(trial@u, u)
    v = perp[np.argmax(np.linalg.norm(perp, axis=1))]
    v /= np.linalg.norm(v)
    basis = np.stack((u, v, np.cross(u, v)))
    display = (xyz-origin)@basis.T
    # Translate the radical for a compact molecular drawing; its bond and
    # electronic directions remain unchanged. The right panel uses original
    # coordinates for all native domain assignments.
    display[groups[1]] += np.array([3.6, .2, .5])-display[probe]
    plt.rcParams.update({'font.size':9, 'axes.titlesize':10, 'pdf.fonttype':42})
    fig = plt.figure(figsize=(7.4, 3.25))
    left = fig.add_subplot(121, projection='3d')
    right = fig.add_subplot(122)
    colors = {'H':'#eeeeee','C':'#536474','N':'#4866c7','O':'#d9564d','S':'#d6af2d'}
    for a, b in oracle.primary_topology.bonds:
        line = display[np.array([a, b])-1]
        left.plot(*line.T, color='#71808b', lw=2, zorder=1)
    for i, symbol in enumerate(record['atoms']):
        left.scatter(*display[i], s=90 if symbol!='H' else 55,
                     color=colors.get(symbol,'#8b7aa8'), edgecolor='#46535c', lw=.6)
        if i in {*target_atoms, probe} or symbol != 'H':
            label = f'{symbol}{i+1}' if i in {*target_atoms, probe} else symbol
            left.text(*(display[i]+[0., .1, .18]), label, fontsize=8)
    for atom in {*target_atoms, probe}:
        left.scatter(*display[atom], s=190, facecolors='none', edgecolors='#bc2674', lw=1.6)
    seen = []
    for site in record['electronic_pivot_seeds']:
        atom = site['atom']-1
        if atom not in {*target_atoms, probe}: continue
        for direction in site['directions']:
            delta = .25*np.array(direction)@basis.T
            endpoint = display[atom]+delta
            if any(np.linalg.norm(endpoint-p)<1.e-8 for p in seen): continue
            seen.append(endpoint)
            left.plot(*np.stack((display[atom], endpoint)).T, color='#bc2674', lw=1.2)
            left.scatter(*endpoint, s=22, marker='D', color='#bc2674')
    left.set_box_aspect((2., 1., .8)); left.view_init(elev=55, azim=-85)
    left.set_axis_off(); left.set_title('(a) Pivots and electronic directions', pad=0)
    grid = np.linspace(-5.4, 5.4, 161)
    xx, yy = np.meshgrid(grid, grid)
    positions = origin+xx.ravel()[:,None]*u+yy.ravel()[:,None]*v
    samples = np.repeat(xyz[None], len(positions), axis=0)
    samples[:, groups[1]] += (positions-xyz[probe])[:,None]
    scores = binding.domain_scores_cartesian(samples)
    owners = binding.domain_partition.minimum_scores(scores).reshape(xx.shape)
    right.contourf(xx, yy, owners, levels=np.arange(len(pairs)+1)-.5,
                   colors=('#dce9f4','#f8e6d5','#e3eedb','#e9dff0')[:len(pairs)])
    right.contour(xx, yy, (scores[:,0]-scores[:,1]).reshape(xx.shape),
                  levels=[0], colors='#5a6270', linestyles='--', linewidths=1.)
    palette = ('#3175a1','#c47535','#5f8c3d','#835fa1')
    theta = np.linspace(0, 2*np.pi, 721)
    for i, (a, b) in enumerate(pairs):
        center = (xyz[a]-origin)@basis.T
        ring = center[:2]+4.*np.column_stack((np.cos(theta),np.sin(theta)))
        candidates = np.repeat(xyz[None],len(ring),axis=0)
        point = origin+ring[:,0,None]*u+ring[:,1,None]*v
        candidates[:,groups[1]] += (point-xyz[probe])[:,None]
        owner = binding.domain_partition.minimum_scores(binding.domain_scores_cartesian(candidates))
        right.plot(ring[:,0],ring[:,1],color='#9aa2a9',lw=.8,ls=':')
        ring[owner != i] = np.nan
        right.plot(ring[:,0],ring[:,1],color=palette[i%len(palette)],lw=2.)
        right.scatter(*center[:2],s=50,color=palette[i%len(palette)],edgecolor='white',zorder=4)
        right.annotate(f'{record["atoms"][a]}{a+1}',center[:2],xytext=(0,8),
                       textcoords='offset points',ha='center',weight='bold',color=palette[i%len(palette)])
    molecule = display[groups[0],:2]
    for a, b in oracle.primary_topology.bonds:
        if a-1 in groups[0] and b-1 in groups[0]:
            right.plot(*display[np.array([a,b])-1,:2].T,color='#6b7177',lw=1.,alpha=.7)
    right.set(xlim=(-5.4,5.4),ylim=(-5.4,5.4),xlabel=r'$x$ / $\AA$',ylabel=r'$y$ / $\AA$')
    right.set_aspect('equal');right.set_title('(b) Approach cells and exposed arcs')
    right.text(.03,.03,f'Attacking {record["atoms"][probe]}{probe+1}; $d=4$ '+r'$\AA$',
               transform=right.transAxes,fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    fig.subplots_adjust(left=.01,right=.97,bottom=.15,top=.9,wspace=.02)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,bbox_inches='tight');fig.savefig(output.with_suffix('.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('root',type=Path);parser.add_argument('output',type=Path)
    args = parser.parse_args();draw(args.case,args.root,args.output)
