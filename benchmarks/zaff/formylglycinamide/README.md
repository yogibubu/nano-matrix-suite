# Formylglycinamide C5/C7 ZAFF benchmark

Formylglycinamide, `HCO-NH-CH2-CO-NH2`, is the smallest capped glycine model
that contains both peptide bonds and the backbone torsions used for peptides
and proteins.

| case | definition | relaxed B3LYP-D3BJ phi/psi | diagnostic hydrogen bond |
|---|---|---:|---|
| C5 | exact trans minimum, `Cs` | `-180.000/-180.000 deg` | backbone N-H ... O=C(carbonyl), 2.193 A |
| C7 | unconstrained C7 basin seeded near `-60/+60 deg` | `-80.849/+65.972 deg` | terminal N-H ... O=C(formyl), 2.070 A |

No torsion is blocked in either production optimization. C5 was optimized with
`Symmetry=Follow` from an exactly projected structure and Gaussian retained
`Cs` (`NOp=2`) through optimization and frequency analysis. C7 is not defined
by exact `-60/+60` angles: those values select its initial basin and the
geometry then relaxes freely.

The checked-in seed XYZ files were generated with MMFF94s torsion constraints,
but are starting geometries only. The first Gaussian two-link calculations
also retained frozen torsions and are therefore recorded solely as a
constrained basin audit. They are not minima and are never promoted as QM
references. The accepted references come from independent inputs containing
no ModRedundant constraints and inheriting no constrained checkpoint.

Both free calculations converged at
`B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ` with 33 real vibrational
frequencies. Their electronic energies are -377.941737716 Eh (C5) and
-377.943169820 Eh (C7), placing C7 0.898659 kcal/mol below C5 at this level.
The reference XYZ files preserve the common atom order frozen in
`manifest.json`.

The exact `Cs` label belongs only to the C5 QM geometry and Hessian. ARCHITECT
forces the effective point group to `C1` for both PIC and SONIC construction;
global SONIC symmetrization and point-group projection are disabled. The two
resulting SONIC definitions have the same 33 names and coordinate families.

The joint typing audit in `results/shared_atom_class_fit_audit.json` finds the
same 12 atom classes in C5 and C7. All 58 valence primitives have shared atom-
class signatures; C7 alone contains an additional diagnostic H...O distance,
which is excluded from the transferable bonded-class core and left to the
nonbonded model. Averaging the two local diagonal curvatures within each shared
signature gives normalized RMS residuals of 3.16% for bonds, 6.53% for angles
and 3.95% for out-of-plane coordinates. Torsions give 14.70% and connect
different minima, so their final common parameters must come from one joint
multi-minimum Fourier surface rather than averaged local harmonic constants.

`results/joint_hydrogen_bond_nonbonded.json` contains the shared nonbonded
extension. Each possible intramolecular H bond uses a Morse-exponential
polynomial through `u^4`, constrained to zero slope and the relaxed QM
curvature at its minimum; both the energy and every polynomial correction
vanish exponentially at dissociation. Only atoms 1, 6, 9 and 12 may change
charge. Each H/O pair exchanges an exactly opposite
`A exp[-3(r-r0)]` charge, so total charge is conserved and all other charges
remain constant. The two-conformer CM5 RMS residual is 0.00330 e.

The promoted joint 2D surface is in `results/joint_multiminimum_fourier.json`.
It uses 13 adaptively selected constrained-QM energies, while the relaxed
torsional E/G/H conditions at the independently optimized C5 and C7 structures
are imposed exactly. The regularized fit has a 0.139 kcal/mol prescan RMS and
retains positive torsional Hessians at both minima. A global relaxed ZAFF map
is deliberately left outside this revision and will be evaluated separately.

An independent unconstrained GFN2-xTB 6.7.1 basin audit gave C5 at
`-180.0/+180.0` and C7 at `-79.5/+70.1`; it is retained only as evidence that
both seeds enter the intended basins.

The next ARCHITECT sequence is applied independently to C5 and C7:

1. promote each Gaussian log, including its analytic Cartesian Hessian, into
   the ORACLE/SMITH state;
2. build the planned ZAFF field;
3. acquire `0,+/-h,+/-2h` local-SONIC energy/gradient points;
4. diagnose torsional couplings and compile the physical local-SONIC runtime;
5. validate Cartesian energy, gradient and Hessian and compare the two
   conformers with common provenance.

The accepted remote jobs are
`20260720-142857-g16-formylglycinamide_c5_cs_opt_freq` and
`20260720-142420-g16-formylglycinamide_c7_unconstrained_opt_freq`.
