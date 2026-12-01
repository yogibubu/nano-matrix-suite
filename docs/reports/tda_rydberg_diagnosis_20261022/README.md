# Rydberg extent diagnostic

No production parameter or response Hamiltonian has been changed. The exploratory prototype uses the fixed PBE0/AVTZ references and a_response=.225. No reference energies enter the model potentials. This is diagnosis on inspected systems, not an independent benchmark.

The original atom-population K has no direct information about the real radial extent of the particle. The diagnostic replaces its virtual atom-population contraction by matrix elements of unit atom-source potentials. Only one-electron integrals are computed; J remains original Ohno and no backend response ERIs are used.

`v_A(r)=erf(sqrt(alpha_A)*|r-R_A|)/|r-R_A|`, `alpha_A=pi*eta_A^2/2`. The width uses the original resident hardness: two identical Gaussian model charges have onsite interaction eta_A. Point-source potentials are a separate diagnostic control.

The posteriori variant uses unchanged state vectors and strengths: `Delta omega=a_response*<X|(K_original-K_spatial)|X>`, applied only to states preassigned as Rydberg. Compact assigned valence states have exactly zero posteriori shift. This is an energy correction, not a re-solved response or a vibronic/derivative model.

| Molecule | Assigned / requested Rydberg | Original max / eV | Point posterior max / eV | Gaussian posterior max / eV |
| --- | ---: | ---: | ---: | ---: |
| cytosine | 1/1 | 0.4846 | 0.0498 | 0.0075 |
| imidazole | 4/4 | 0.9543 | 0.3113 | 0.2868 |
| pyridine | 7/7 | 0.9509 | 0.4338 | 0.4533 |
| pyrrole | 5/5 | 1.2164 | 0.4833 | 0.4525 |
| thymine | 3/3 | 0.4354 | 0.6321 | 0.6620 |
| uracil | 1/1 | 0.2240 | 0.8647 | 0.9090 |

## Assessment

The Gaussian posteriori variant strongly reduces the largest aromatic Rydberg errors, but the uracil control worsens to approximately 0.91 eV and several individual states overshoot. This form is not adopted as a universal correction. A pure constant Rydberg shift or a new atom-distance tail is not justified by this test. The spatial diagnostic supports investigating the extent information lost in atom populations, alongside imported orbital energies and state assignments.

Full re-diagonalizations on pyridine, pyrrole and imidazole are archived separately from fixed-vector Rayleigh corrections. Applying the spatial K to the whole space moves valence states and can change root mixing. The reported maximum-error table uses the same preassigned Rydberg targets, without selecting states by their error.

The original energy decomposition (orbital gap + 2J - aK) reconstructs the stored eigenvalues to 1.14e-12 eV. This is a numerical implementation check, not a physical accuracy bound.

Raw one-electron model-potential matrices and eigenvectors are retained on Oracle in `/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/tda_rydberg_diagnosis_20261022/`. Reproduce with `diagnose_tda_rydberg_extent.py --system SYSTEM` and optionally `--solve`, then `summarize_tda_rydberg_extent.py`.
