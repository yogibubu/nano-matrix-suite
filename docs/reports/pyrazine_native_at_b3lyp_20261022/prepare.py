from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'packages/matrix-gaussian/src'))
from matrix_gaussian.fchk import read_gaussian_fchk
O=Path(__file__).parent;f=read_gaussian_fchk(ROOT/'docs/reports/pyrazine_b3lyp_631gs_ah_20261022/pyrazine_s1_refined.fchk');native=np.load(ROOT/'docs/reports/tda_pyrazine_s1_minimum_20261022/minimum.npz')['coordinates_bohr'];perm=np.array([3,2,5,4,0,1,7,6,9,8]);assert np.array_equal(f.atomic_numbers[perm],[6]*4+[7]*2+[1]*4)
mass=np.array([12.]*4+[14.00307400443]*2+[1.00782503223]*4);source=f.cartesian_coordinates_bohr[perm];a=source-np.average(source,axis=0,weights=mass);b=native-np.average(native,axis=0,weights=mass);u,s,vh=np.linalg.svd(a.T@(mass[:,None]*b));R=u@np.diag([1,1,np.linalg.det(u@vh)])@vh;target=a@R+np.average(native,axis=0,weights=mass)
mode=f.normal_modes.reshape(24,10,3)[2][perm]@R;mode/=np.sqrt(np.sum(mass[:,None]*mode*mode));np.savez_compressed(O/'input.npz',coordinates_bohr=target,reference_coordinates_bohr=native,dft_nu10a_cartesian=mode,masses_amu=mass)
(O/'input.json').write_text(json.dumps(dict(source='GDV TDA-B3LYP/6-31G(d) minimum, full analytic Hessian, 24 positive modes',dft_frequency_cm=float(f.harmonic_frequencies_cm[2]),permutation_native_to_gdv=perm.tolist(),proper_rotation_determinant=float(np.linalg.det(R)),no_optimization=True),indent=2)+'\n')
