# Functional comparison with plasmonX

Sources reviewed on 25 December 2026:
- https://github.com/plasmonX/plasmonX
- its docs/source/input_sections and docs/source/post_analysis.rst
- https://doi.org/10.1016/j.cpc.2026.110035
- Lafiosca et al.: https://doi.org/10.1021/acs.jctc.3c00177

No plasmonX code or numerical data are used by the implementation.

| Capability | TRINITY implementation | Qualification/scope |
| --- | --- | --- |
| Frequency-dependent atomic charge/dipole response for Ag/Au | omega_fqfmu.py | Gaussian Coulomb, homogeneous material; existing controls plus new coupled tests |
| Atomically varying external molecular potential | optical_potential.py | Existing finite-space quantum response; not interchangeable with site sampling |
| Molecular site fields and coherent Raman contraction | sers.py, pyscf_response.py | Backend-independent records now connected; uniform-field limit tested |
| Reciprocal molecule/environment polarization | optical_feedback.py | Finite supplied molecular transition space; direct-block comparison tested |
| Atomistic surface and dielectric interior | dielectric_core.py | Spheres and EPOC ellipsoids; now combined with molecular feedback |
| Iterative/on-the-fly atomic response | omega_matrixfree.py | Bounded pair tiles; direct/iterative comparison tested; not a fast-multipole method |
| Heterogeneous atoms/alloys | omega_alloy.py | Separate atomistic owner; dielectric core combination is not connected |
| Optical scans and induced multipoles | metal_response.py | Fields, charges, dipoles, total dipole and extinction exported |
| General triangulated BEM, DPCM and IEFPCM | Not present in this SERS path | Ellipsoid/sphere boundaries do not replace arbitrary meshes |
| General surrounding dielectric/solvent in the atomistic response | Not connected | Metal optical constants are inputs; this is not a solvent embedding implementation |
| Dedicated sodium/graphene response models | Not supplied by this Ag/Au path | Do not infer graphene qualification by changing material numbers |
| Separate optical absorption/scattering analysis and density-volume exports | Partial | Extinction and fields exist; no equivalent dedicated analysis suite |

The selected SERS model deliberately retains spherical and ellipsoidal
boundaries. General triangulated BEM is outside its scope and is not proposed
as an implementation gap to close. Specific solvent interactions are represented
by explicit molecular degrees of freedom rather than new continuum shapes.
Graphene and sodium are separate material models. No general feature-parity or
physical-accuracy ranking is claimed.
