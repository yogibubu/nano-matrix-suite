"""Read finished GDV analytic results and track the D2h nu10a displacement."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'packages/matrix-gaussian/src'))
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
O=Path(__file__).parent
ref=read_gaussian_fchk(O/'pyrazine_s1_d2h.fchk');end=read_gaussian_fchk(O/'pyrazine_s1_refined.fchk');assert np.array_equal(ref.atomic_numbers,end.atomic_numbers)
mr=ref.masses_amu;rr=ref.cartesian_coordinates_bohr;yy=end.cartesian_coordinates_bohr;ar=rr-np.average(rr,axis=0,weights=mr);by=yy-np.average(yy,axis=0,weights=mr)
u,s,vh=np.linalg.svd(by.T@(mr[:,None]*ar));rot=u@np.diag([1,1,np.linalg.det(u@vh)])@vh;aligned=by@rot
refmw=gaussian_cartesian_modes_to_mass_weighted(ref.normal_modes,ref.masses_amu);cart=end.normal_modes.reshape(24,10,3)@rot;finalmw=gaussian_cartesian_modes_to_mass_weighted(cart,end.masses_amu)
overlap=abs(refmw@finalmw.T);target=4;order=np.argsort(overlap[target])[::-1];candidates=[dict(mode=int(k+1),frequency_cm=float(end.harmonic_frequencies_cm[k]),overlap=float(overlap[target,k]),squared_overlap=float(overlap[target,k]**2)) for k in order[:5]]
s=(O/'pyrazine_gdv_s1_refine.log').read_text();assert 'Normal termination' in s and 'Doing CIS/TDA second derivatives' in s
report=dict(method='TDA-B3LYP/6-31G(d), GDV j32+',derivative_route='analytic TDA Hessian, Freq=Analytic, confirmed by completed log',gradient_max=float(np.max(abs(end.cartesian_gradient_hartree_per_bohr))),positive_modes=int(sum(end.harmonic_frequencies_cm>0)),frequencies_cm=end.harmonic_frequencies_cm.tolist(),parent_D2h_nu10a_cm=float(ref.harmonic_frequencies_cm[target]),tracked_candidates=candidates,geometry_mass_weighted_rmsd_bohr=float(np.sqrt(np.sum(mr[:,None]*(ar-aligned)**2)/sum(mr))),rigid_rotation_determinant=float(np.linalg.det(rot)),scope='Final full-space curvature classification and Cartesian mode overlap after mass-weighted rigid alignment; lower-symmetry modes may mix, so report overlap rather than transfer Wilson labels solely by frequency')
(O/'gdv_final_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
