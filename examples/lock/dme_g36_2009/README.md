# Dimethyl ether G36 observations

This example freezes the 6830 assigned ground-state transition components from
Table A.1 of Endres *et al.*, A&A **504**, 635 (2009), DOI
`10.1051/0004-6361/200912409`. The public machine-readable table is identified
by CDS/VizieR DOI `10.26093/cds/vizier.35040635`.

`observations.csv.gz` contains observed frequencies, individual uncertainties,
published ERHAM calculated frequencies and residuals, quantum numbers, source,
torsional species, blend feature identity, and a frequency-independent frozen
training/validation/test role. The published residuals use all observations and
are retained as an external reference; they are not described as blind results.

Rebuild from a VizieR TSV response with:

```bash
python examples/lock/dme_g36_2009/import_vizier.py tablea1.tsv --check
```

`fit_native_erham.py` exercises the general LOCK ERHAM backend.  The backend
uses the table-driven `B_kprq` basis of Groner: a term is defined by Fourier
orders `q`, signed-K change `kappa`, powers `p,r`, cosine/sine character, and
real/imaginary character.  The same implementation handles one or two,
equivalent or non-equivalent periodic motions; no DME-specific operator is in
the solver.

Run the native 34-parameter fit with:

```bash
PYTHONPATH=packages/matrix-rovib/src python \
  examples/lock/dme_g36_2009/fit_native_erham.py \
  --workers 8 --iterations 8 --mixed-iterations 4
```

The checked result retains every one of the 6830 assigned components and the
frozen training/validation/test split.  The final component RMS is 0.70616 MHz,
compared with 0.71364 MHz for the published expanded ERHAM catalog.  Collapsing
components with a common measured feature gives 2941 features and a 0.16601
MHz RMS.  The archive has no experimental intensity column; LOCK therefore
computes and freezes the blend weights at the declared initial model from its
eigenvectors, a 300 K Boltzmann population and the reported 1.302 D b-axis
dipole.  The catalog also contains
the native strength and the propagated standard uncertainty of every component.

The EA correction is discrete rather than empirical.  LOCK first tracks the
adiabatic K_a identity, then reconstructs K_c in ERHAM IDIAG energy order after
the tunnelling Hamiltonian has been added.  This handles genuine asymmetry
doublet inversions.  Pure tunnelling energies use the full two-axis Wigner
projection with the ERHAM molecular-symmetry phase, while rotational
tunnelling terms use the common general `B_kprq` assembler.

`qualify_erham_core.py` checks the analytic rho-axis derivatives against
central differences, all ERHAM symmetry codes and projection signs, dense
versus direct symmetry-sector eigenvalues, and timings through `J=80`:

```bash
python examples/lock/dme_g36_2009/qualify_erham_core.py
```
