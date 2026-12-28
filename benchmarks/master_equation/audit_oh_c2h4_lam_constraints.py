"""Audit acquired torsional gradients in the physical constrained tangent space.

No new electronic point is evaluated. Profile torques are derivatives of the
fixed seed constraints, using the existing SMITH geometric phase derivatives.
"""
from pathlib import Path
import argparse,json,socket,sys


def run(root):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    root=root.resolve()
    sys.path[:0]=[str(p) for p in sorted((root/'field_runtime/packages').glob('*/src'))]
    import numpy as np
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.local_torsion import build_local_torsion_section
    from matrix_smith.local_torsion_reconditioning import recondition_local_torsion_section
    from matrix_smith.evaluation import build_gic_b_matrix
    packet=np.load(root/'field_preparation/INT1/conditional_harmonic.npz')
    reference=packet['xyz'];m=packet['masses'];weights=np.repeat(m,3)
    definition=read_gic_definition_from_xyzin(root/'field_preparation/INT1/reference.xyzin')
    bonds=[(1,7),(1,2)]
    base=build_local_torsion_section(definition,reference,m,central_bonds=bonds)
    results=[]
    for folder in sorted((root/'lam_acquisition').glob('INT1_*/*')):
        path=folder/'result.json'
        if not path.exists():continue
        source=json.loads(path.read_text());rotor=0 if source['rotor']=='OH' else 1
        left,right=bonds[rotor];axis=reference[right-1]-reference[left-1];axis/=np.linalg.norm(axis)
        moving=np.array(base.moving_atoms[rotor])-1
        delta=reference[moving]-reference[right-1];a=np.deg2rad(source['relative_angle_deg'])
        seed=reference.copy()
        seed[moving]=reference[right-1]+delta*np.cos(a)+np.cross(axis,delta)*np.sin(a)+(delta@axis)[:,None]*axis*(1-np.cos(a))
        section=build_local_torsion_section(definition,seed,m,central_bonds=bonds)
        ids=list(section.torsion_indices)
        Bs=np.asarray(build_gic_b_matrix(section.definition,coordinates_angstrom=seed).rows)[ids]
        derivative=Bs@section.rotor_velocity(seed,rotor)
        row=source['best'];x=np.array(row['xyz_angstrom']);g=np.array(row['gradient_cartesian_hartree_per_A'])
        Cy=np.asarray(build_gic_b_matrix(section.definition,coordinates_angstrom=x).rows)[ids]
        multipliers=np.linalg.solve((Cy/weights)@Cy.T,(Cy/weights)@g)
        residual=g-Cy.T@multipliers
        _,conditioning=recondition_local_torsion_section(section,x)
        results.append(dict(rotor=source['rotor'],angle_deg=source['relative_angle_deg'],
            evaluations=source['evaluations'],optimizer_converged=source['converged'],
            constrained_torque_hartree_per_rad=float(multipliers@derivative),
            projected_cartesian_gradient_max_hartree_per_A=float(np.max(abs(residual))),
            mass_weighted_tangent_gradient_norm=float(np.linalg.norm(residual/np.sqrt(weights))),
            local_constraint_condition_number=float(np.linalg.cond((Cy/weights)@Cy.T)),
            reported_SAM_gradient_max=row['sam_gradient_max'],source_point=row['point'],
            reconditioned_section_audit=conditioning))
    target=root/'lam_acquisition/INT1_constraint_audit.json'
    target.write_text(json.dumps(dict(new_electronic_evaluations=0,rows=results),indent=2)+'\n')
    for row in results:print(row,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
