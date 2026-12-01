# BANE-B comparison with established capture programs

Scope: gas-phase capture by variable-reaction-coordinate transition-state theory
(VRC-TST). Status checked against the BANE-B implementation and its benchmark
records on 9 November 2026. “Available” means the operation is exposed by a
BANE-B owner. “Partial” means either that the operation requires a separate
owner or that matched numerical behavior has not been demonstrated. The
comparison separates the loose entrance, activated inner barriers, and
pressure-dependent kinetics.

Reference implementations:
[VaReCoF 2026.9.1](https://tcg.cse.anl.gov/papr/codes/varecof.html) and its
[2026 manual](https://tcg.cse.anl.gov/papr/codes/varecof/rotd.doc),
[POLYRATE 2023 Revision B](https://zenodo.org/records/8309384) (manual
sections 11 and 13), [KinBot/rotdPy VRC workflow](https://github.com/zadorlab/KinBot/wiki/Variable-reaction-coordinate-transition-state-theory-(VRC%E2%80%90TST)-calculations),
and [EStokTP/VaReCoF](https://doi.org/10.1039/D5CP01744K).

| Operation | Reference capability | BANE-B status |
| --- | --- | --- |
| Canonical, energy-only and energy/total-angular-momentum flux | VaReCoF and POLYRATE support these ensembles. | Available. The canonical and two resolved owners are separate. The resolved owner integrates finite angular-momentum shells. Matching the measure and energy zero remains necessary for comparisons with pointwise external grids. |
| One facet, exposed multifacet union, separated-fragment limit | VaReCoF and POLYRATE have spherical single- and multifacet surfaces. VaReCoF also includes independently optimized channel surfaces. | Available for a sphere, exposed unions, and the separated spherical limit. Separate channel labels on the global union are retained. VaReCoF's independent-channel approximation is a distinct calculation and is not a BANE-B production route. |
| Plane facets | VaReCoF supplies plane and mixed sampling options. | Available. Fragment-attached planes and mixed spherical/planar boundaries share the canonical, energy-only and fixed-`(E,J)` integration. Union and intersection define the exposed patches. |
| Pivots and reference frames | VaReCoF and POLYRATE accept user-defined pivots and frames. KinBot and EStokTP also provide automated starting constructions. | Available. Frozen ORACLE contacts and SMITH relative poses supply the frame and initial sites. Ring centroids and direction seeds for lone pairs and spin-bearing sites enter the variational search. Directions derived from local bonds are chemical starting estimates. |
| Continuous refinement at fixed energy and angular momentum | POLYRATE interpolates each radial minimum with a local three-point fit. VaReCoF can enumerate user-defined radial and pivot grids. | Partial. Canonical pivot/radius refinement is continuous. Resolved selection uses the minimum on a finite family, including locally enriched grids and angular deformations. A continuous per-cell radial interpolant has not been qualified. |
| Isotopes and rotor types | Atomic, linear and nonlinear fragments are supported. | Available for canonical capture and the supported resolved rotor combinations. Atom–atom and low-rotor-rank resolved cases require a separate orbital treatment and have no general automatic dispatch in the classical resolved route. |
| Electronic states, statistical weights, spin and symmetry numbers | POLYRATE accepts electronic degeneracy and uses reactant partition functions. VaReCoF can carry several potential components through sampling and corrections. | Available for declared electronic levels and statistical weights on a common mechanical surface. Distinct uncoupled electronic surfaces can be optimized separately and combined on a common energy and J grid. Reactant and dividing-surface symmetry numbers enter separately. Geometric equivalence of facets and physical electronic/nuclear-spin weights are separate operations. |
| Conserved internal states and reverse rate | VaReCoF supplies conserved-mode convolution. POLYRATE computes reverse dissociation by equilibrium and has explicit electronic and vibrational partition inputs. | Partial. BANE-N has state convolution and statistical entrance/escape matching. The standard BANE-B result contains transitional flux. A single VaReCoF/POLYRATE-style input-to-reverse-rate benchmark with matched internal states and partition weights remains open. |
| Electronic interaction and corrections | VaReCoF supports analytical surfaces, direct Gaussian/Molpro sampling, one-dimensional and callable corrections, and a correction path during post-processing. POLYRATE supports analytical surfaces or direct dynamics. EStokTP automates preparation of high-level and relaxation corrections. | Available for analytical fields, Cartesian energy callables and reference-based radial corrections. Direct, failure-aware electronic evaluation of every integration pose and external post-processing correction formats lack matched coverage. The project workflows acquire and qualify electronic points before integration. |
| Constrained relaxation and kinetic response | Standard reference workflows document geometry-relaxation corrections. | Available in BANE-B with either relaxed energies and rigid kinetics or the induced metric and locked inertia. The NH3 + Br and OH + methanol comparisons isolate these terms on fixed published potentials. |
| Sampling accuracy, restart and parallel execution | VaReCoF controls uncertainty per facet and uses MPI checkpointed sampling. POLYRATE has MPI Monte Carlo. | Available for paired Sobol sampling, independent production, surface checkpoints and reuse of cached relaxed poses. Threaded and independent-process execution are available. Distributed MPI sampling with the same per-facet stopping and failure policies has no matched implementation. |
| Close-contact policy and surface diagnostics | VaReCoF supports an explicit minimum interfragment atomic distance and minimum-energy reporting by facet. | Partial. BANE-B screens the support of qualified surfaces and evaluates disjoint exposed facets. A user-defined VaReCoF-style atom-pair exclusion and equivalent per-facet minimum reporting are not a standard shared interface. |
| Dynamical recrossing and rigid-body trajectories | VaReCoF supplies `sampling` and `rfactor` for flux-weighted trajectories launched from the dividing surface. | Available in the canonical rigid-fragment route. BANE-B samples the incoming positive-flux distribution, propagates reversed pairs with MIFUNE and reports the time-dependent transmission and its uncertainty. The fixed-`(E,J)` route retains the variational positive flux. |
| Inner tunnelling and pressure dependence | POLYRATE applies its semiclassical tunnelling options to reaction-path calculations. VaReCoF hands off fluxes to MESS. KinBot and EStokTP organize larger workflows. | Adjacent owners. BANE-A handles activated inner-channel tunnelling, BANE-N handles statistical matching and pressure dependence, and BANE-B has an explicitly specified coupled-channel quantum route. These operations do not establish one-to-one equivalence with the activated or network programs. |
| External file compatibility | VaReCoF tools share their own surface/flux formats. POLYRATE has its own input and outputs. | Partial. Archived state counts can be compared and passed into kinetic workflows. Native compatibility with every input, restart and output option is outside the current interface. |

Analytical checks cover planar measure, mixed clipping, electronic threshold
shifts, and flux-side recrossing. A matched external comparison still requires
the same electronic and conserved-state normalization, potential, and
rotational measure. The audit does not establish
complete feature parity. The implementation and evidence are indexed in
the [BANE-B guide](vrc_tst.md).
