"""Transport an acquired modal field to a supplied geometry and Hessian.

No electronic calculation is launched. The source finite polynomial is
translated and transformed before replacing its harmonic Hessian. This is a
declared composite field, not derivatives recalculated at the new geometry.
"""
import argparse,json,hashlib
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.parsers import read_gaussian_log_geometry,read_gaussian_log_cartesian_hessian
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def align(source,target,masses):
    a=source-np.average(source,axis=0,weights=masses)
    b=target-np.average(target,axis=0,weights=masses)
    u,_,v=np.linalg.svd((a*masses[:,None]).T@b)
    R=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
    return a@R+np.average(target,axis=0,weights=masses),R


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('field','dipole','source_geometry','target_xyz','output'):
        p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    harmonic=p.add_mutually_exclusive_group(required=True)
    harmonic.add_argument('--harmonic-log',type=Path)
    harmonic.add_argument('--harmonic-fchk',type=Path,help='Unambiguous final harmonic geometry and Hessian from a formatted checkpoint')
    harmonic.add_argument('--harmonic-hessian',type=Path,help='Published CFOUR FILE15 Cartesian Hessian, atomic units')
    p.add_argument('--harmonic-frame-xyz',type=Path,help='Explicit Cartesian frame for the published Hessian, same atom order')
    mechanical=p.add_mutually_exclusive_group()
    mechanical.add_argument('--anharmonic-log',type=Path,help='Replace mechanical F3/F4 by an acquired Gaussian normal-mode QFF')
    mechanical.add_argument('--anharmonic-cartesian',type=Path,help='Complete published Cartesian F3/F4 and their reference geometry')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    a=dict(np.load(args.field));d=dict(np.load(args.dipole));mol=read_gaussian_fchk(args.source_geometry)
    masses=np.asarray(mol.masses_amu);mass=np.repeat(masses,3);n=len(a['frequencies_cm'])
    rows=[x.split() for x in args.target_xyz.read_text().splitlines()[2:] if x.strip()]
    # Atom identity is explicit; equivalent atoms retain source order.
    from matrix_chem.topology.elements import atomic_symbol
    atoms=[atomic_symbol(int(z)) for z in mol.atomic_numbers]
    unused=list(range(len(rows)));order=[]
    for atom in atoms:
        k=next(k for k in unused if rows[k][0]==atom);unused.remove(k);order.append(k)
    target=np.array([[float(x) for x in rows[k][1:4]] for k in order])
    target,_=align(target,mol.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM,masses)
    if args.harmonic_fchk is not None:
        from matrix_gaussian.fchk import lower_to_symmetric
        high=read_gaussian_fchk(args.harmonic_fchk)
        if (not np.array_equal(high.atomic_numbers,mol.atomic_numbers)
                or not np.allclose(high.masses_amu,masses,atol=1e-8,rtol=0)):
            raise ValueError('harmonic atom order or masses differ; explicit remapping required')
        highxyz=high.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
        H=lower_to_symmetric(high.cartesian_hessian_lower)
    elif args.harmonic_log is not None:
        high=read_gaussian_log_geometry(args.harmonic_log)
        if list(high.atoms)!=atoms:raise ValueError('harmonic atom order differs; explicit remapping required')
        highxyz=high.coordinates_angstrom
        H=read_gaussian_log_cartesian_hessian(args.harmonic_log)
    else:
        if args.harmonic_frame_xyz is None:raise ValueError('published Cartesian Hessian requires an explicit frame')
        frame=[line.split() for line in args.harmonic_frame_xyz.read_text().splitlines()[2:] if line.strip()]
        if [line[0] for line in frame]!=atoms:raise ValueError('published Hessian frame atom order differs')
        highxyz=np.array([[float(x) for x in line[1:4]] for line in frame])
        raw=args.harmonic_hessian.read_text().split()
        if int(raw[0])!=len(masses) or len(raw[2:])!=len(mass)**2:
            raise ValueError('CFOUR FILE15 dimension mismatch')
        H=np.array([float(x.replace('D','E')) for x in raw[2:]]).reshape(len(mass),len(mass))
        if not np.allclose(H,H.T,atol=1e-10):raise ValueError('published Cartesian Hessian is not symmetric')
    _,R=align(highxyz,target,masses)
    operator=np.kron(np.eye(len(masses)),R.T)
    H=operator@H@operator.T
    xyz=target-np.average(target,axis=0,weights=masses)
    ext=np.column_stack([np.tile(axis,len(masses))*np.sqrt(mass) for axis in np.eye(3)]+
                        [(np.cross(np.tile(axis,(len(masses),1)),xyz)*np.sqrt(masses[:,None])).ravel() for axis in np.eye(3)])
    Q=np.linalg.qr(ext,mode='complete')[0][:,6:]
    values,vectors=np.linalg.eigh(Q.T@(H/np.sqrt(np.outer(mass,mass)))@Q)
    if np.any(values<=0):raise ValueError('stable projected harmonic Hessian required')
    w=np.sqrt(values)*HESSIAN_EIGENVALUE_TO_CM
    L=(Q@vectors).T
    b=L.T/np.sqrt(mass)[:,None]*(HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE))/np.sqrt(w)[None,:]
    old=a['cartesian_displacement_bohr']
    T=np.linalg.lstsq(old*np.sqrt(mass)[:,None],b*np.sqrt(mass)[:,None],rcond=None)[0]
    displacement=((target/BOHR_TO_ANGSTROM)-mol.cartesian_coordinates_bohr).ravel()
    delta=np.linalg.lstsq(old*np.sqrt(mass)[:,None],displacement*np.sqrt(mass),rcond=None)[0]
    c3=a['cubic_cm'];c4=a['semidiagonal_quartic_cm']
    mechanical_T=T;mechanical_delta=delta
    if args.anharmonic_log is not None:
        from itertools import permutations
        from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
        from matrix_gaussian.parsers import read_gaussian_log_normal_modes,hessian_input_from_gaussian_log
        qff=read_gaussian_reduced_normal_qff(args.anharmonic_log)
        nm=read_gaussian_log_normal_modes(args.anharmonic_log)
        source=hessian_input_from_gaussian_log(args.anharmonic_log)
        printed=np.asarray(nm.modes)*np.sqrt(mass)[None,:]
        printed/=np.linalg.norm(printed,axis=1)[:,None]
        # Printed eigenvectors retain the force table's phase; diagonalizing
        # the archived Hessian restores precision before coordinate transport.
        from matrix_gaussian.fchk import lower_to_symmetric
        val,vec=np.linalg.eigh(source.cartesian_hessian/np.sqrt(np.outer(mass,mass)))
        modes=vec[:,-n:].T
        modes*=np.sign(np.sum(modes*printed,axis=1))[:,None]
        if np.min(np.sum(modes*printed,axis=1))<.99:
            raise ValueError('printed source modes do not resolve the Hessian eigenvector phases')
        wa=np.asarray(qff.harmonic_frequencies_cm)
        if not np.allclose(np.sqrt(val[-n:])*HESSIAN_EIGENVALUE_TO_CM,wa,atol=.05):
            raise ValueError('anharmonic source Hessian and force table disagree')
        src=source.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
        aligned,rot=align(src,target,masses)
        oldmechanical=(modes/np.sqrt(mass)[None,:]).T*(HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE*wa))[None,:]
        oldmechanical=np.kron(np.eye(len(masses)),rot.T)@oldmechanical
        mechanical_T=np.linalg.lstsq(oldmechanical*np.sqrt(mass)[:,None],b*np.sqrt(mass)[:,None],rcond=None)[0]
        mechanical_delta=np.linalg.lstsq(oldmechanical*np.sqrt(mass)[:,None],((target-aligned)/BOHR_TO_ANGSTROM).ravel()*np.sqrt(mass),rcond=None)[0]
        c3=np.zeros((n,)*3);c4=np.zeros((n,)*4)
        for tensor,entries in ((c3,qff.cubic_cm),(c4,qff.quartic_cm)):
            for key,value in entries.items():
                for perm in set(permutations(key)):tensor[perm]=value
    translated3=c3+np.einsum('ijkl,l->ijk',c4,mechanical_delta)
    new3=np.einsum('abc,ai,bj,ck->ijk',translated3,mechanical_T,mechanical_T,mechanical_T,optimize=True)
    new4=np.einsum('abcd,ai,bj,ck,dl->ijkl',c4,mechanical_T,mechanical_T,mechanical_T,mechanical_T,optimize=True)
    if args.anharmonic_cartesian is not None:
        with np.load(args.anharmonic_cartesian) as source:
            aligned,rot=align(source['coordinates_bohr']*BOHR_TO_ANGSTROM,target,masses)
            O=np.kron(np.eye(len(masses)),rot.T)
            old_displacement=((target-aligned)/BOHR_TO_ANGSTROM).ravel()@O
            F3=source['F3']+np.einsum('ijkl,l->ijk',source['F4'],old_displacement)
            cart=O.T@b
            new3=np.einsum('abc,ai,bj,ck->ijk',F3,cart,cart,cart,optimize=True)*CM_PER_HARTREE
            new4=np.einsum('abcd,ai,bj,ck,dl->ijkl',source['F4'],cart,cart,cart,cart,optimize=True)*CM_PER_HARTREE
    D3=d['D3_repeated_model'];D2=d['D2']+np.einsum('aijk,k->aij',D3,delta)
    D1=d['D1']+np.einsum('aij,j->ai',d['D2'],delta)+.5*np.einsum('aijk,j,k->ai',D3,delta,delta)
    D0=d['D0']+d['D1']@delta+.5*np.einsum('aij,i,j->a',d['D2'],delta,delta)+np.einsum('aijk,i,j,k->a',D3,delta,delta,delta)/6
    # Keep the acquired dipole polynomial coherent at every derivative order.
    # The high-level source supplies the Hessian, not a replacement property.
    D1high=D1@T
    np.savez_compressed(out/'field.npz',frequencies_cm=w,cubic_cm=new3,semidiagonal_quartic_cm=new4,
                        cartesian_displacement_bohr=b,normal_modes=L,
                        quartic_coverage='complete' if args.anharmonic_cartesian else 'semidiagonal')
    np.savez_compressed(out/'dipole.npz',D0=D0,D1=D1high,
                        D2=np.einsum('aij,ik,jl->akl',D2,T,T,optimize=True),
                        D3_repeated_model=np.einsum('aijk,il,jm,kn->almn',D3,T,T,T,optimize=True))
    (out/'geometry.xyz').write_text(str(len(atoms))+'\ncomposite equilibrium geometry\n'+''.join(
        f'{s} {x:.12f} {y:.12f} {z:.12f}\n' for s,(x,y,z) in zip(atoms,target)))
    report=dict(frequencies_cm=w.tolist(),source_modal_displacement=delta.tolist(),
        weighted_tangent_residual=float(np.linalg.norm((old@T-b)*np.sqrt(mass)[:,None])/np.linalg.norm(b*np.sqrt(mass)[:,None])),
        D1_relative_change=float(np.linalg.norm(D1high-D1@T)/np.linalg.norm(D1@T)),
        source_sha256={str(v):hashlib.sha256(v.read_bytes()).hexdigest() for v in
            (args.field,args.dipole,args.source_geometry,args.target_xyz,args.harmonic_log,args.harmonic_fchk,args.harmonic_hessian,args.harmonic_frame_xyz,args.anharmonic_log,args.anharmonic_cartesian) if v is not None},
        mechanical_source='complete published Cartesian QFF' if args.anharmonic_cartesian else ('acquired anharmonic log' if args.anharmonic_log else 'acquired modal field'),
        mechanical_source_modal_displacement=mechanical_delta.tolist(),
        harmonic_source=('published Cartesian Hessian' if args.harmonic_hessian else
                         'formatted harmonic checkpoint' if args.harmonic_fchk else 'acquired harmonic log'),
        quartic_coverage='complete' if args.anharmonic_cartesian else 'semidiagonal',
        approximation='Relocated acquired force polynomial and coherent B3LYP dipole through repeated-index D3; supplied Cartesian Hessian projected into the target-geometry Eckart subspace. New electronic derivatives at the target geometry were not acquired.')
    (out/'composite.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
