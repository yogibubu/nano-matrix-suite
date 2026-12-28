"""Prepare a finite periodic acquisition proposal; never launch electronic jobs."""
import argparse,hashlib,itertools,json,socket
from pathlib import Path
import numpy as np
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',type=Path);p.add_argument('output',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--resolve-axial-alias',action='store_true',help='Prepare four off-grid axial fit points per surface; no new validation points')
    group.add_argument('--resolve-mixed-gap',action='store_true',help='Prepare six S1 points resolving mixed response and the near-degenerate region')
    group.add_argument('--refresh-s1-validation',action='store_true',help='Propose four new S1 validation points and explicitly promote the four old failed controls to training')
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(parents=True,exist_ok=True)
    chart=build_vibronic_esalc_chart(a.inputs/'p-terphenyl.xyzin')
    edges={tuple(sorted(p.atoms)) for p in chart.primitives if p.function=='R'}
    bonds=sorted({tuple(sorted(b)) for e in chart.periodic_coordinate_estimates if e.family=='TORSION' for b in e.central_bonds})
    if len(bonds)!=2:raise ValueError('Expected two independently retained bridge rotors')
    components=[]
    for left,right in bonds:
        adjacency={i:set() for i in range(1,len(chart.reference_coordinates_angstrom)+1)}
        for x,y in edges-{(left,right)}:adjacency[x].add(y);adjacency[y].add(x)
        component={left};front=[left]
        while front:
            for other in adjacency[front.pop()]-component:component.add(other);front.append(other)
        if right in component:raise ValueError('Cyclic bond')
        # Rotate the smaller terminal phenyl fragment, keeping the central ring.
        if len(component)>len(adjacency)/2:component=set(adjacency)-component
        components.append(sorted(i-1 for i in component))
    rows=[];sources={}
    for state in (('S1',) if a.resolve_mixed_gap or a.refresh_s1_validation else ('S0','S1')):
        field=read_gaussian_vibronic_data(next((a.inputs/'inputs').glob('p-terphenyl*'+state+'-f.fchk')))
        sources[state]=field['sha256'];base=field['coordinates_bohr']*BOHR_TO_ANGSTROM
        if a.refresh_s1_validation:
            points=[('validation',x,y) for x,y in ((15,15),(45,30),(30,105),(89.9375,90.0625))]
        elif a.resolve_mixed_gap:
            points=[('fit',x,y) for x,y in ((85,90),(95,90),(90,85),(90,95),(30,60),(60,30))]
        elif a.resolve_axial_alias:
            points=[('fit',x,y) for x,y in ((30,0),(90,0),(0,30),(0,90))]
        else:
            points=[('fit',x,y) for x,y in itertools.product((0,60,120),repeat=2) if (x,y)!=(0,0)]
            points += [('validation',x,y) for x,y in itertools.product((30,90),repeat=2)]
        for purpose,phi,psi in points:
            xyz=base.copy()
            for (left,right),indices,angle in zip(bonds,components,(phi,psi)):
                center=xyz[left-1].copy();axis=xyz[right-1]-center;axis/=np.linalg.norm(axis)
                v=xyz[indices]-center;t=np.deg2rad(angle)
                xyz[indices]=center+v*np.cos(t)+np.cross(axis,v)*np.sin(t)+np.outer(v@axis,axis)*(1-np.cos(t))
            label=lambda v:f'{v:03d}' if isinstance(v,int) else f'{v:.4f}'.replace('.','p')
            name=f'pterphenyl-{state}-{purpose}-{label(phi)}-{label(psi)}'
            route='#p PBE1PBE/6-31G(d,p)'+(' TD=(Singlets,Root=1)' if state=='S1' else '')+' Force'
            text=f'%chk={name}.chk\n%mem=128GB\n%nprocshared=32\n{route}\n\nFinite periodic torsion proposal: {purpose}\n\n0 1\n'
            text+=''.join(f'{int(z):3d} {x: .12f} {y: .12f} {zz: .12f}\n' for z,(x,y,zz) in zip(field['atomic_numbers'],xyz))+'\n'
            path=a.output/(name+'.gjf');path.write_text(text)
            rows.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),state=state,purpose=purpose,relative_angles_deg=[phi,psi],route=route))
    report=dict(status='proposed-awaiting-explicit-approval',host=socket.getfqdn(),protocol='dvr-sparse-analytic-fit.v1',
        new_electronic_job_budget=len(rows),existing_equilibrium_anchors=2,threads_per_job=32,memory_gb_per_job=128,
        maximum_concurrent_jobs=2,source_sha256=sources,central_bonds=bonds,rotating_atom_indices_zero_based=components,
        fit='Two-dimensional pi-periodic Fourier function, energy and analytic-gradient constraints; four held-out geometries per surface',
        nuclear_model='Two coupled periodic torsions with the remaining modes as a harmonic bath',
        dense_grid_policy='Evaluate analytic fit only; no additional QM points for DVR grid convergence',files=rows)
    if a.resolve_axial_alias:
        report.update(existing_completed_electronic_jobs=26,total_electronic_budget_after_revision=34,
            purpose='Resolve Fourier alias in the original 60-degree training grid using off-grid single-axis energies and gradients; retain all original reserved validation geometries',
            fit='Augment the existing periodic E/G training data; the original four held-out geometries per surface remain excluded')
    if a.resolve_mixed_gap:
        report.update(existing_completed_electronic_jobs=34,total_electronic_budget_after_revision=40,
            purpose='Resolve the S1 mixed torsional response and local shape around the reserved (90,90) near-degenerate S1/S2 geometry; do not acquire or fit any original reserved geometry',
            fit='Augment S1 training data only; retain its four original reserved geometries. All S0 work is complete and preserved')
    if a.refresh_s1_validation:
        report.update(existing_completed_electronic_jobs=40,total_electronic_budget_after_revision=44,
            promote_reserved_files=[f'pterphenyl-S1-validation-{x:03d}-{y:03d}.gjf' for x,y in itertools.product((30,90),repeat=2)],
            purpose='Explicitly revise the S1 data partition: incorporate all four failed old controls into training and acquire four fresh independent validation geometries; S0 remains qualified and unchanged',
            fit='Freeze S1 models using the 23 existing S1 geometries before comparing the four new controls; none of the four new controls enters a fitting objective')
    (a.output/'proposal.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))


if __name__=='__main__':main()
