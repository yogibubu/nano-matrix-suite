# Glycine conformer II: ESALC and adiabatic torsion

This benchmark uses G16.C02 at B3LYP-D3BJ/6-31G* and the same glycine atom
order and single-mode Hessian stencil as the conformer-I benchmark. `compare.py`
generates the 24-mode ESALC-I/ESALC-C PT2D comparison. The saved
`comparison.json` and reference checkpoint allow inspection without repeating
the 97 electronic displacement calculations.

`torsion_relaxed.py` acquired 64 individually relaxed torsional points. The
scan changes conformational branch; `confined_dvr.py` retains only the smooth
well containing conformer II. `torsion_bath_curvatures.py` acquired 43
constrained Hessians on that well. `adiabatic_levels.py` obtains the transverse
23-mode zero-point energy from each Hessian, and `confined_dvr.py` solves a
variable-inertia DVR with zero amplitude at the well boundaries. Only levels
below the smaller boundary potential are included in the partition function.

`thermochemistry.py` compares harmonic, SPT, direct bound-level DVR, and
finite-domain Wang--Landau models for conformers I and II. It fits the *positive
gaps* of each DVR ladder as a constant positive gap times the exponential of a
sum of Gaussians. The Gaussian correction decays away from the fitted region;
the partition function still uses only the DVR-certified bound domain. The
highest-level population and the stochastic Wang--Landau discrepancy must be
checked before interpreting high-temperature results.
