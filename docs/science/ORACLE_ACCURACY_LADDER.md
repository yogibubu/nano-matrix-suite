# ORACLE and the valence accuracy ladder

The reference notation is the accuracy ladder defined in the JCP_IS1
manuscript, *Topology-Dependent Refinement of Molecular Structures and
Vibrational Properties*.

| Layer | Meaning in ORACLE | Applicability |
| --- | --- | --- |
| L0, L1, PL2, L2, L3 | Valence electronic-structure rung supplied by the calculation | mutually exclusive baseline choice |
| CV | Core--valence structural layer, empirical or supplied from an MP2 CV calculation | transversal; available from L0 onward and retained on promotion |
| BL1 | Conjugation refinement in the covalent bond field | on top of L1 only |
| PL1 | BL1 plus selected pair-local classes, currently including the H-bond class | on top of L1 only |

The software therefore never treats CV as a rung and never uses “BDPCS3” as the
name of ORACLE's correction service. `matrix_chem.accuracy_ladder` exposes the
validated layer model, primitive targets and weighted back-transformation in
the redundant primitive space (PIC).

## CV: two representations with different owners

ORACLE applies the `CV_radial` posterior geometry transformer to every
supported covalent PIC stretch:

\[
w_{AB}=\exp\!\left[-\left(\frac{R_{AB}-R^0_{AB}}
{1.3R^0_{AB}}\right)^2\right],\qquad
\Delta R^{\rm CV}_{AB}=w_{AB}(\alpha_A+\alpha_B),
\]

where (R^0_{AB}=R_A^{\rm cov}+R_B^{\rm cov}) and

\[
\alpha_Z=R_Z^{\rm cov}(\beta_{0,p}+\beta_{1,p}n_v).
\]

The fitted period lines are `(-4.1889094413, 0.5212770805)` for period 2 and
`(-7.2988006002, 0.8169634536)` for period 3; the resulting amplitudes are in
milliangstrom. Hydrogen has zero atomic amplitude. No extrapolation is made
outside H, B--F and Al--Cl.

During optimization LINK does not repeatedly apply a geometry transformer. It
adds the differentiable pair potential

\[
E_{\rm CV}=\sum_{AB}B_{AB}\exp(C_{AB}R_{AB})
\]

and its exact Cartesian gradient and Hessian to the backend result. The atomic
log-amplitudes and period decay constants are the joint structural reduction
stored in `matrix_chem.structural_corrections`; they are deliberately distinct
from the posterior geometry parameters. In a LINK input deck this is enabled
with `%CoreValence=Exponential` (or route keyword `CV=Exponential`).

## From L1 to BL1 and PL1

For C=C and C=S stretches, BL1 uses the JCP_IS1 local form

\[
\Delta R_X=A_X\exp[-((R_X-R_X^{\rm ref})/\sigma_X)^2],
\]

with (A_X=-\Delta R_X^{\rm CV}), (R_X^{\rm ref}) equal to the sum of
Pyykkö double-bond radii, and

\[
\sigma_X=\min(|R_{\rm double}-R_{\rm single}|,
|R_{\rm triple}-R_{\rm double}|)/1.5.
\]

PL1 adds the currently calibrated O--H···O(H) pair correction

\[
\Delta R_{\rm H\cdots O}=0.030
\exp[-((R_{\rm H\cdots O}-2.15)/0.50)^2]
\frac{1+\cos(\pi-\theta_{\rm OHO})}{2}\quad\text{angstrom}.
\]

ORACLE perceives N/O/P/S donor--acceptor contacts continuously, both within and
between fragments, but it does not attach the O--H···O(H) parameters to
uncalibrated chemical classes. During pair-local reconstruction the corrected
covalent bonds are held fixed. If no Cartesian Hessian metric is available,
the deformation penalty follows the JCP_IS1 ranking torsion < angle < stretch
with default weights 1, 100 and 1000.

Disconnected fragments are joined by hydrogen-bond pseudo-bonds when present;
otherwise ORACLE adds a deterministic nearest-pair minimum spanning tree. Thus
intermolecular and intramolecular hydrogen bonds use the same PIC family and
PL1 equation whenever they lie in the calibrated class.

The public end-to-end workflow is:

```bash
oracle refine-l1 molecule-l1.xyzin -o molecule-pl1.xyzin
```

The source and destination must differ. ORACLE reanalyzes the corrected
Cartesians so topology, symmetry, synthons and PIC fingerprints all refer to the
output geometry, then writes `#ACCURACY_LADDER_REFINEMENT` with source checksum,
enabled layers, target counts, iterations and final residual.

## Handoff to the ARCHITECT/ZAFF force-field compiler

When an enriched XYZ contains `#CARTESIAN_HESSIAN`, ARCHITECT evaluates energy,
gradient and Hessian analytically for each radial correction. With
\(\mathbf e=(\mathbf x_i-\mathbf x_j)/r\),

\[
\nabla_i V=V'(r)\mathbf e,\qquad
\mathbf H_{ii}=V''(r)\mathbf e\mathbf e^T+
\frac{V'(r)}{r}(\mathbf I-\mathbf e\mathbf e^T).
\]

It subtracts the Cartesian correction before auditing both the frozen
redundant PIC basis and a nonredundant local-SONIC basis. The PIC branch is

\[
\mathbf F_\mathrm{PIC}=\mathbf A_\mathrm{PIC}^T\mathbf H_\mathrm{QM}^{(x)}
\mathbf A_\mathrm{PIC}-\mathbf A_\mathrm{PIC}^T
(\mathbf H_\mathrm{el}^{(x)}+\mathbf H_\mathrm{UFF-vdW}^{(x)})
\mathbf A_\mathrm{PIC}.
\]

The
pair potentials are (q_iq_j/r_{ij}) and
(D_{ij}[(x_{ij}/r_{ij})^{12}-2(x_{ij}/r_{ij})^6]), with geometric UFF
mixing. ARCHITECT retains the full minimum-norm PIC matrix for audit and constructs
a spectrally filtered, sparse typed model. Atomic types are compressed only
when element, continuous synthon descriptors and incident Hessian-curvature
fingerprints lie within explicit tolerances. Primitive types also require
compatible reference values and diagonal curvatures.

Native ZAFF construction uses ARCHITECT and compares PIC with local-only SONIC
at equal projected-Cartesian spectral error:

```bash
python -m matrix_architect.cli build molecule.xyzin \
  --output molecule.zaff.json --workers 0 --coupling-policy hybrid
```

The command writes the versioned `#PIC_FORCE_FIELD` section, including source
units, thresholds, atom and primitive types, QM and refitted equilibrium values,
typed diagonal constants, retained chemically local couplings, coupling alerts,
torsional cosine/sine coefficients, the sparse and full PIC Hessians and their
Cartesian reconstruction residuals. The typed equilibrium parameters are
refitted so the bonded gradient cancels the analytic electrostatic plus UFF-vdW
gradient at the QM equilibrium geometry; the residual force is recorded. It
automatically separates only those initially equivalent parameter types whose
equality obstructs force balance and records the number of such splits. The
contract also records the charge source, enabled subtractions, 1--4 scale and RMS norms of
the QM, electrostatic, UFF-vdW and residual Cartesian Hessians. Electrostatics
uses complete CM5 at the paired QM level and the canonical ORACLE
electronegativity vector otherwise; other population analyses are never used.
1--2 and 1--3 pairs are excluded; 1--4 pairs are scaled; distant
and disconnected inter-fragment pairs are included with full weight.

The production writer is fail-fast: it does not emit a usable field unless the
typed equilibrium-parameter fit cancels the total Cartesian gradient within the
contract tolerance. An explicit diagnostic override may serialize a failed fit
to guide type splitting or a richer Fourier model, but that state is not a
valid MM parameterization.

The provisional default Morse scale, 2.215, is the median HF result of short
B3LYP/6-31G(d) H2, HF and CO scans (individual fitted scales 1.506, 2.215 and
2.631). The corresponding scan RMSE values are 86, 128 and 132 microhartree.
This small calibration set establishes a reproducible initial value, not a
universal constant; the complete inputs and machine-readable results live
under `benchmarks/oracle_force_field`.

Ordinary valence angles can use either the harmonic form or

\[
V_\theta=A[\cos(\theta)-\cos(\theta_0)]^2.
\]

The cosine form is the default and its amplitude and refitted angle reproduce
the bonded gradient and curvature at the QM geometry. It is never used for a
linear primitive: an angle perceived at 165 degrees or above is represented by
the two regular, orthogonal `linear_bend` components and remains quadratic.

Stretching functions are selectable as harmonic, Morse, or inverse distance.
The Morse exponent uses the explicit empirical rule
`alpha=s*sqrt(BO)/(r_cov,i+r_cov,j)`, where the continuous bond order and
covalent radii come from the frozen synthons and `s` is user controlled. The
dissociation limit and refitted `R0` then reproduce the local QM gradient and
curvature. The inverse-distance option uses `A(1/r-1/R0)^2`; it has a finite
dissociation limit and zero asymptotic force without introducing an
undetermined higher-order coefficient. Any nonphysical solution falls back to
the harmonic function and records the reason in `[FUNCTIONAL_FORMS]`.

For a torsion, the native model starts from two fixed-phase periodicities and
solves their amplitudes against the required bonded gradient and curvature at
the QM geometry. Local saturated or threefold environments use `(2,3)`;
unsaturated and remaining environments use `(1,2)`. Both the condition number
of this two-by-two system and the coefficient amplification are serialized. A
singular or unsafe solution is replaced by one phase-flexible term that still
matches both derivatives exactly and is explicitly marked as requiring a
torsional scan. `[TORSION_FOURIER_TYPES]` therefore contains one model record
and one or more explicit term records rather than an implicit single barrier.

`--g16-output field.gjf` requests a complete Gaussian `UFF=SoftOnly` input.
The writer maps harmonic/Morse stretches to `HrmStr1`/`MrsStr1`, cosine angles
to `HrmBnd2`, linear bends to `LinBnd1`, and one-dimensional torsions to
`DreiTrs`, and representable stretch--bend couplings to `StrBnd`; units are
converted to Gaussian kcal/mol conventions. Export is fail-fast when another
retained PIC cross term, inverse-distance stretch, artificial pseudo-bond,
out-of-plane primitive, multi-term torsion, or ambiguous atom-type key would
make the translation lossy. `Geom=Connectivity` is always added because the
parameter deck follows an explicit ORACLE connectivity block.

For interoperability tests, `--g16-supported-subset` emits only exactly
representable terms, assigns atom-specific Gaussian types to prevent unintended
type-key expansion, retains only the largest explicit harmonic of a multi-term
torsion, and writes `<input>.audit.json` with every included and omitted term.
Such a file is an audited subset, never an equivalent
serialization of the full ORACLE PIC field.

The only retained significant cross terms are geminal bond--bond, contiguous
angle--angle, bond--angle and angle--torsion terms. Other significant terms are
diagnostics rather than silent parameters. Torsion--torsion coupling is flagged
separately because it can require a two-variable Fourier expansion.
Each allowed class can be selected with a repeated `--coupling-relation`; an
empty off-diagonal model is a diagnostic limit. The chosen policy is serialized
with the force field and exposed by the ARCHITECT GUI.

For the glycine-II audit the common translation/rotation space is projected
once and the 24 Cartesian-Hessian eigenvalues are compared directly; a GF
calculation would be redundant because the geometry and metric are identical.
The dense PIC projection has a relative L2 eigenvalue error of
`1.53e-11`. Thus the 30.41% error of the default sparse typed model comes from
typing and omitted couplings, not the PIC span. The Gaussian-supported subset
has a 30.14% error but four sign changes, compared with three for the default
native model.

A joint ablation of typing, thresholds and coupling classes shows that glycine
must retain ten distinct atomic environments and 43 primitive types. The
minimum-error chemical model uses bond--angle plus geminal bond--bond couplings
above 0.005 (41 couplings, 128 fitted scalars, 17.54% error). A high-fidelity
5% criterion reduces this to 24 couplings and 111 scalars at 18.09%; the
balanced Pareto point retains five geminal bond--bond terms and 92 scalars at
20.04%. These molecule-specific results define the validation procedure but do
not yet justify a global default change.

The primitive and correction roles remain distinct from optimization: ORACLE
supplies definitions, targets and local reconstruction; LINK decides which
geometry is visited next; SMITH maps the same primitive source space to SONIC.
TRINITY owns the corresponding harmonic correction in SONIC space, rather
than in the redundant PIC space used by ORACLE.
