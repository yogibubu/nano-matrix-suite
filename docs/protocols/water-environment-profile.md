# Optional water interaction profiles

MOUSE accepts an immutable `GFN2OnsiteProfile` through `GFN2Calculator(onsite_profile=...)`.
The profile shifts atomic shell energy levels, in eV, on explicitly selected
atoms. It changes the core Hamiltonian through the same extended-Hückel
construction used by the standard model, including off-diagonal terms.
The unchanged self-consistent functional, integral kernels and analytic
first/second derivative routines consume the same per-atom shell records.

`water_onsite_profile(atoms, water_fragments, oxygen_shift_ev=...)` constructs
the profile from disjoint O/H/H triples. It modifies oxygen only within those
triples; solute oxygen and water hydrogen retain their standard parameters.
Membership is fixed throughout a calculation and must be regenerated explicitly
when the physical water partition changes. The published GFN2 parameter table
is never edited. An absent or zero profile reproduces the standard model.
A nonzero profile carries a separate electronic-model identity. Neural-network
and symmetry variants are rejected because their combination is unqualified.
The reported numerical qualification concerns the dense CPU calculation path.

```python
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.parameter_profiles import water_onsite_profile

profile = water_onsite_profile(
    atoms, water_fragments=[(12, 13, 14)], oxygen_shift_ev=-2.0,
)
calculator = GFN2Calculator(atoms, onsite_profile=profile)
```

The example is an optional, excitation-environment profile, not a replacement
for the published GFN2 model or a fit of general water thermochemistry.

## Selection and independent evaluation

1. Fit environmental excitation shifts rather than absolute optical gaps.
2. Keep n→π* and π→π* errors separate. Select a sampled parameter only if
   both family MAEs and maximum errors improve or remain unchanged, with
   complete coverage of the qualified training targets.
3. Keep ambiguous state assignments outside calibration; retain their results
   in the accompanying data. State identity uses the existing AO transition-
   density metric, with overlap ≥0.70 and margin ≥0.05.
4. Freeze the parameter before evaluating geometrically selected independent
   structures and chemically distinct charge-transfer controls. Do not refit
   against these controls while calling them independent. Once a control is
   used to design or select another candidate, reclassify it as development
   data and reserve fresh structures for the next prospective evaluation.
5. Use registered KeyMaker `qm.energy.v1` and `qm.hessian.v1` protocols.
   Retain the actual source, inputs, electronic-state matches and resources.
   Do not add numerical convergence keywords to the QM reference routes.
6. Validate the parameterized energy, gradient and Hessian together. Establish
   finite-difference step convergence before attributing a mismatch to an
   analytic derivative. Keep the production SCF settings unchanged.

The MOUSE manuscript archive `data/mouse-water-profile-20261025/` contains the
sampled −2 to +2 eV grid, frozen −2 eV selection, independent uracil hydrates,
DMABN controls, and ground/excited-state derivative checks. The two state
families remain distinct in all reported statistics. Profiles outside the
integer-occupation response domain are rejected by the existing solver checks.

## Gaussian charge interaction

`matrix_gfn2.gaussian_charge.gaussian_charge_coulomb` supplies the radial
Coulomb interaction of two normalized spherical Gaussian charges, together
with its first and second distance derivatives. For densities
`rho(r) = q exp(-r²/sigma²)/(pi^(3/2) sigma³)`, the interaction per charge
product is `erf(R/sqrt(sigma_A²+sigma_B²))/R`. A zero width denotes a point
charge; at least one width must be positive. The implementation uses finite
coincident-center limits and a common series for the value and derivatives.
It requires only NumPy and the Python standard library.

The numerical radial qualification is
`tools/qualification/qualify_gaussian_charge.py`.

### Molecular SCC profile and Hessians

`GaussianSCCProfile(atom_widths_bohr, weight)` defines a fixed atomic partition:
positive widths identify the Gaussian region; zero widths identify its
complement. Only couplings between the two regions change. Intraregion
interactions retain the standard SCC kernel. The cross interaction is
`(1-weight) gamma_native + weight erf(R/sigma)/R`, where `sigma` is the width
on the Gaussian atom. Each contribution retains its unit-charge Coulomb tail.
The profile is immutable and uses the same matrix and radial derivatives in
the SCF, ground-state CPSCF, analytic Hessian actions and mixed molecular
response entering the TDA Hessian. ALPB electronic and geometry responses
remain coupled through the existing solvent routines.

```python
from matrix_gfn2.gaussian_scc import GaussianSCCProfile

profile = GaussianSCCProfile((0.0,)*12 + (4.0, 2.0, 2.0)*4, weight=0.8)
calculator = GFN2Calculator(
    atoms, temperature_kelvin=0.0, electrostatic_profile=profile,
    alpb_solvent="water",
)
```

This is an optional experimental model; standard GFN2 remains the default.
An absent or zero-weight profile reproduces the standard energy, gradient and
Hessian action exactly. Nonidentity profiles have a separate model identifier
and propagate through Hessian worker options. The molecular qualification
covers the dense CPU route for a water dimer and uracil with one/four waters,
in vacuum and ALPB water, including S0 and matched n→π*/π→π* TDA roots.
It checks central differences of gradients at three step sizes, Hessian
reciprocity, translational invariance and zero-profile identity. The numerical
records and exact runtime sources are archived with the MOUSE manuscript in
`data/mouse-water-gaussian-hessian-20261025/`.

Sparse/FMM, symmetry and neural-network combinations with a nonidentity
Gaussian SCC profile are outside this qualification and are rejected.
Derivative qualification establishes consistency with this energy model;
its environmental-shift accuracy is assessed separately.


## Auxiliary three-parameter comparison

The optional Gaussian profile selected on 22 uracil–four-water geometries
uses weight 0.8, oxygen width 4 bohr and hydrogen width 2 bohr. Standard GFN2
remains the default. Only interregion SCC monopole interactions change;
solute and intrawater interactions and the TDA response parameters retain
their standard values. No derivative implementation is changed by calibration.

The fixed grid spans weights 0.2–0.8, oxygen widths 2/4/6 bohr and hydrogen
widths 0.5/1/2 bohr. Selection balances local n→π* and π→π* means and maxima,
requires complete resolved-state coverage, and uses CT only as a nonregression
condition. A candidate must also satisfy the existing mixed-response residual
guard. Leave-one-geometry-out selection varies all three parameters within
this common admissible domain. Six additional SEEKER geometries provide a
prospective check; their reference values are never used to refit parameters.

On the six prospective geometries the n→π* MAE/maximum changes from
0.042777/0.121783 to 0.038769/0.089667 eV. Five resolved π→π* targets give
0.073278/0.154913 to 0.070521/0.146478 eV. The unmatched high-level π→π*
assignment remains documented and excluded from both model statistics.
The final profile passes the full vacuum/ALPB ground- and excited-state
Hessian qualification. Sources, parameter grid, fold selections, exact
source inventory and prospective records are archived in the MOUSE paper's
`data/mouse-water-balanced-20261025/` directory.


## Auxiliary constant oxygen-width comparison

The constant-width comparison exposes one oxygen width scale and no mixture
or hydrogen parameter:

```python
from matrix_gfn2.gaussian_scc import water_oxygen_gaussian_profile
profile = water_oxygen_gaussian_profile(
    atoms, water_fragments=[(12, 13, 14)], width_scale=2.5,
)
calculator = GFN2Calculator(
    atoms, temperature_kelvin=0.0, electrostatic_profile=profile,
)
```

The reference oxygen width is sqrt(2/pi)/U_O = 1.765638 bohr, from the
published atomic Hubbard parameter. The selected scale 2.5 gives an effective
oxygen width of 4.414094 bohr. The mixture weight is fixed at one. Explicit
water-region membership distinguishes its point hydrogen sites from solute
atoms: no water-H interaction and no intraregion pair receives this correction.
The Gaussian charge is normalized and retains its Coulomb tail. No charge is
rescaled. Native H interactions remain native; in a fixed-charge application
H sites retain their original point-charge Coulomb interactions. TIP3P
charges and Lennard-Jones parameters need no hydrogen extension for this form.
This compatibility of the interaction form is separate from the quantum
lower-layer excitation comparisons reported here.

All 28 examined hydrate geometries and both three-pose CT systems are now
development controls. The one-parameter selection minimizes combined CT
mean/maximum error while keeping both local-family means/maxima unchanged or
lower. Neither CT-molecule mean increases. Individual CT maxima are reported:
p-nitroaniline changes by +0.001943 eV. The stricter all-molecule-maxima rule
retains the standard model; this alternative selection is also archived.
The optional profile is not a replacement for standard GFN2.

The selected profile passes 42 gradient/Hessian-action comparisons and 21
consistency checks in vacuum and ALPB water. The analytic radial derivative
equations are unchanged; only pair selection and profile construction extend
the qualified interface. The actual runtime and all grid values are retained
in the manuscript data/mouse-water-oxygen-20261025 directory.


## Final one-scale hydrogen-bond-role example

This compact parametrization example demonstrates that MOUSE can assess a
parameter hypothesis against electronic-state energies and analytic first and
second derivatives within the same calculation interface. An extensive water
parametrization is outside the scope of this example. Standard GFN2 remains
the default.

```python
from matrix_gfn2.water_role_gaussian import water_hbond_gaussian_profile

profile = water_hbond_gaussian_profile(
    atoms, water_fragments=[(12, 13, 14)],
    solute_acceptors=acceptor_indices,
    solute_donor_bonds=donor_heavy_atom_hydrogen_pairs,
    width_scale=3.0,
)
calculator = GFN2Calculator(
    atoms, temperature_kelvin=0.0, electrostatic_profile=profile,
    alpb_solvent="water",
)
```

All indices are zero based. Water membership, solute acceptor candidates and
solute donor bonds are explicit immutable topology inputs. The role of each
water varies continuously with geometry. For a D-H...A contact, define
`s = ((1 + cos(DH, HA))/2)^2 / |HA|^6`. Summing water-donor contacts gives
`S_D`; summing water-acceptor contacts gives `S_A`. The water-donor fraction is
`w_D = S_D/(S_D + S_A)`. A topology with only one role has its corresponding
constant fraction; with neither role the fraction is one half.

The oxygen width is `sigma_O = alpha sigma_0 [w_D + (1-w_D)/2]`, with
`sigma_0 = sqrt(2/pi)/U_O`. Only `alpha` is adjustable. The factors one and
one half encode an effective donor/lone-pair width convention, not a physical
bond-energy ratio. At alpha=3, the limiting widths are 5.296913 and 2.648456
bohr. No hydrogen parameter, charge scaling or fitted role-selector constant
is introduced. Only water-O/solute SCC monopole couplings change.

Geometry derivatives of the role fraction and oxygen width enter both the
SCC gradient and the molecular response/Hessian. The role profile is immutable
and carries its topology, widths and selector definition in the model identity.
The same dense CPU and solvent qualification domain applies as above.

All 28 uracil hydrates and both three-pose CT systems are development data.
Selection requires complete qualified-state coverage and non-increasing mean
and maximum errors separately for n-pi*, pi-pi*, DMABN CT and nitroaniline CT.
The fixed-ratio grid selects alpha=3; all 34 leave-one-geometry-out folds and
both leave-one-CT-molecule-out checks retain it. These are internal development
checks. The two-width construction remains available for parameter studies;
`water_hbond_gaussian_profile` fixes the ratio for the reported one-scale model.

The MOUSE manuscript archive `data/mouse-water-roles-20261025/` contains the
selection grid, fold records, individual state matches, derivative checks and
actual calculation sources. The fitted electronic shifts establish the scope
of this example; they do not define a general water thermochemistry model.
