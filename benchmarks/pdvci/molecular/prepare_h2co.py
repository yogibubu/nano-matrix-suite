"""Recover rectilinear dipole derivatives using existing QM points only."""
import bootstrap  # noqa: F401 -- source-tree package paths
import os,json
from pathlib import Path
import numpy as np
os.environ['MATRIX_H2CO_CACHE_ONLY']='1'
from benchmarks.trinity_esalci_h2co_gdv import compare as source
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import acquire_modal_property_derivatives_from_gradients
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

root=Path(__file__).parent
ref=read_gaussian_fchk(source.SOURCE)
xyz=source.align_eckart(ref.cartesian_coordinates_bohr,ref.cartesian_coordinates_bohr)
backend=source.GDVH2CO(xyz)
central=backend.point(backend.reference_xyz)
mass=np.repeat(source.MASSES,3)
values,vectors=np.linalg.eigh(np.asarray(central['hessian'])/np.sqrt(np.outer(mass,mass)))
cart_modes=vectors[:,-6:]/np.sqrt(mass[:,None])
def geometry(s):
    return source.align_eckart(xyz+(cart_modes@s).reshape(4,3),xyz)
archive=np.load(source.FIELD_OUT)
field=SonicVPT2Input(**{name:archive['esalcc_'+name] for name in (
    'harmonic_sonic','cubic_sonic','quartic_sonic','metric_sonic',
    'metric_first_sonic','metric_second_sonic','pseudopotential_cm')},quartic_coverage='semidiagonal')
w,modes,f3,f4,g1,g2=_modalize_sonic_field(field)
gamma=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
transform=modes/gamma[None,:]
saved_transform=np.asarray(json.loads(source.OUT.read_text())['esalcc_acquisition']['sonic_displacements_per_dimensionless_mode'])
rotation=np.linalg.solve(saved_transform,transform)
if np.max(abs(rotation-np.diag(np.diag(rotation))))>1e-8:
    raise ValueError('modal transformation is not the expected phase alignment')


def jacobian(s):
    point=backend.point(geometry(s)*BOHR_TO_ANGSTROM)
    step=1e-4
    tangent=np.column_stack([((geometry(s+step*np.eye(6)[i])-geometry(s-step*np.eye(6)[i]))/(2*step)).ravel() for i in range(6)])
    return np.asarray(point['dipole_jacobian'])@tangent
prop=acquire_modal_property_derivatives_from_gradients(jacobian,saved_transform,component_count=3,
        step_dimensionless=.16,single_mode_only=True)
np.savez_compressed(root/'h2co_common_field.npz',frequencies_cm=w,f3_cm=f3,f4_cm=f4,
    g1_cm=g1,g2_cm=g2,pseudopotential_cm=field.pseudopotential_cm,
    dipole_first=np.einsum('ai,ij->aj',prop.first,rotation),
    dipole_second=np.einsum('aij,ik,jl->akl',prop.second,rotation,rotation),
    dipole_third=np.einsum('aijk,il,jm,kn->almn',prop.third,rotation,rotation,rotation),
    xyz_bohr=xyz,modal_cartesian=archive['esalcc_modal_cartesian']@rotation,masses_amu=source.MASSES)
(root/'h2co_preparation.json').write_text(json.dumps(dict(source=str(source.FIELD_OUT),
    method='B3LYP/6-31G(d)',cached_points=backend.cached_points,new_qm_points=backend.new_points,
    frequencies_cm=w.tolist(),quartic='single-mode stencil; preserve saved mixed-term coverage',
    dipole='analytic Cartesian Jacobians, single-mode displacements +/-0.16',units='dimensionless q; energy cm-1; dipole atomic units'),indent=2)+'\n')
# Minimal electronic job only to generate Molpro's native exchange-file layout.
lines=['***,PDVCI interface format probe; not a comparison result','memory,32,m','orient,mass','geometry={','4','H2CO']
lines += [a+' '+ ' '.join(f'{v:.14f}' for v in row*BOHR_TO_ANGSTROM) for a,row in zip(source.ATOMS,xyz)]
lines += ['}','mass,iso','basis=sto-3g','label1','hf','frequencies,sym=auto','{xsurf,onlyhead=1','disk,where=home,dump=\'h2co_format.pot\'}']
(root/'molpro_format_probe.inp').write_text('\n'.join(lines)+'\n')
print((root/'h2co_preparation.json').read_text())
