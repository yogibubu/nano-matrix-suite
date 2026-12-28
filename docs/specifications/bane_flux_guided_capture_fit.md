# Flux-guided construction of capture surfaces

The inputs are the fragments, their symmetries and reaction contacts, the
entrance basins to be enclosed, the electronic backend and level of theory, and
the temperatures and channels to be resolved. The electronic method, fit family,
selection rules, and convergence tolerances are fixed in the run manifest.
Orientations, dividing surfaces and the number of QM points follow from these
inputs. The frozen manifest and checkpoints permit resumption on the same
geometries. Use one initial angular resolution per symmetry-distinct path,
one acquisition budget per batch and one family of Sobol sequences across
the benchmark. Record these choices before the runs so comparisons across
systems use the same policy.

1. **Construct the initial PES.** Use the ORACLE/SMITH contacts to enumerate
   symmetry-distinct attack paths. For each path take a rigid radial scan over
   the interval defined by the scaled van der Waals radii, with five nodes
   equally spaced in the normalized R⁻⁴ coordinate. Cover inequivalent
   orientations with an initial low-discrepancy angular design. Fit energies
   and Cartesian gradients with a scalar reference field and its
   regularized Hermite residual in the native rigid-fragment coordinates.
   Select the residual scales from the frozen candidate grid by leaving out
   a whole geometry and its energy and gradients, with symmetry handled
   together. Complete the radial scans with the native scalar corrections.
   Preserve the long-range asymptote and
   the C² exterior joins. Deduplicate points by fragment symmetry and
   check electronic state and force quality before admitting them.
2. **Establish the capture domain.** Build the complete dividing surfaces
   from the same contacts. Apply the native enclosure test to every designated
   entrance basin before minimizing a flux. Support the short-range limit
   with those same basin geometries and check it explicitly with a finer
   radial grid. A numerical grid edge requires investigation. A geometrically
   certified lower limit can support a constrained minimum. The outer limit
   must be beyond the flux minimum. Keep the enclosure geometries and rules
   fixed across refinements.
3. **Run an acquisition pilot.** Integrate the fitted PES on a scrambled
   Sobol sample and record every pose's contribution by dividing surface,
   temperature and channel. In each temperature-channel cell, retain the
   minimum, its admissible radial neighbors and surfaces whose 95% lower
   flux bound does not exceed the 95% upper bound of that minimum. Normalize
   contributions by the flux of their own surface, temperature and channel.
   Rank novel poses on each retained surface by this fraction. When two
   PESs are available, also rank by the absolute difference in their paired
   pose contributions divided by the preceding surface flux. Alternate the
   queues so the acquisition covers the dominant flux and the poses
   responsible for its change.
4. **Acquire and refit.** Add novel poses in the regions with material flux
   contributions and in the neighborhoods of suspicious wells. A single
   pose, or a connected group within the local fit support, triggers a
   neighborhood check if its flux excess over the preceding PES exceeds
   the flux tolerance. In the first cycle, compare with the median
   contribution of the neighboring sampled orientations in the same cell.
   Sample the radial and angular directions separately from the comparison
   poses. Confirm the discrepancy with new electronic points.
   Keep the original contribution in the quadrature. Apply the
   same geometry, duplicate and diversity rules across systems. Place points
   where the pilot or the electronic evidence calls for them, at nonuniform
   radial and angular spacings when appropriate. Keep the original data,
   electronic method and fit procedure. Fit the cumulative geometries and
   recheck the conservative forces and the continuity of the joins.
5. **Compare and repeat.** Recalculate paired fluxes on a comparison sample
   separate from the acquisition pilot, with the same Cartesian poses and
   contact assignments for both PESs. Record the change at the admissible
   variational minimum and on competing surfaces. Convergence requires the
   magnitude of the paired change plus its 95% replicate half-width to stay
   within the relative tolerance, using the preceding flux as denominator.
   The individual 95% Monte Carlo half-widths must also stay within the
   relative tolerance for both fluxes. If quadrature is the limiting uncertainty,
   extend its sample. If the PES is the limiting uncertainty, return to step
   3. Use a fresh final scramble to check the prospective result if the
   comparison data guided any refinement. The current flux target is 1% at
   each temperature and channel under investigation.

## Preserving capture accuracy during electronic refinement

Capture convergence and electronic validation address different
observables. Freeze the accepted capture interaction and its enclosed
surface family before improving the electronic description. Retain the
control geometries and their energies and gradients outside coefficient
estimation and kernel selection. Report the maximum and root-mean-square
errors for energies and projected gradients on the same controls. For
trajectory work, the electronic controls must cover the configurations
that trajectories visit, including the region after inward crossing.

1. Extend the existing electronic design while preserving each
   configuration, its original role, and the isolated-fragment reference.
   The native radial and contact Sobol blocks expand coverage throughout
   the fitted region. Complete radial scans can supplement the angular
   design in regions with large training deletion errors. In each radial
   completion, include the acquired radii exactly in the analytic
   sampling of the parent field. Check the electronic tolerances at the
   knots before imposing flux constraints.
2. Fit the expanded electronic data with the original physical field
   form and residual family. For a flux-preserving correction, hold the
   physical parameters, site geometry, symmetry, radial curves, overlap
   wall and smooth joins fixed. Vary only the scalar Hermite
   coefficients. Require zero changes in energy and projected gradients
   at acquired scan knots and enforce the declared electronic error
   limits on the training geometries.
3. Use a fixed set of poses for the constrained solve. At every
   temperature and channel, compare the reference minimizing surface
   with the same surface on the candidate. Keep its flux within the
   declared relative band. Require the flux on every other enclosing
   surface to stay above the lower edge of the reference band. This
   prevents a different surface from giving an artificially low minimum.
   Evaluate the flux from the analytic Boltzmann reweighting on the same
   poses. Minimize the correction in the regularized Hermite metric.
   The search starts with the directions of the flux derivatives; if
   the reduced search stalls, add directions for the active electronic
   constraints and current flux derivatives. Continue from the saved
   point with the same solver, data, constraints and remaining budget.
   The pilot band at the reference minima may leave a specified margin
   for numerical uncertainty. Tightening that band uses the saved
   coefficients and the residual iteration budget.
4. Verify the resulting PES on the original electronic controls and
   repeat the variational flux comparison with a separate scrambled
   sample on the complete enclosing grid. Apply the paired confidence
   bound and individual integration precision from step 5 above
   together with the electronic criterion appropriate to the intended
   application. Archive the candidate and keep the accepted capture
   reference if the joint checks fail. A candidate that improves the
   electronic errors but still exceeds the electronic tolerances remains
   a result about fit refinement, with trajectory qualification pending.

Report the unique electronic geometries for the radial design, initial
angular design, each acquisition batch and independent checks. Also report
the electronic level and whether the observations include gradients. Published
direct VRC calculations motivate the savings in electronic geometries, while
comparisons to methods that also fit a PES should count the whole acquisition
and report the achieved flux precision. An application-specific fit such as
the original methanol example can serve as a reference without setting a
universal point budget.

Klippenstein estimates about 10,000 electronic energy evaluations for
direct VRC sampling, and Puzzarini and coauthors including Cavallotti report
tens of thousands for the CN + methylamine study. Cavallotti's later
NN-VRCTST study gives a separate fitted-PES comparison, with 2,970–3,841
training geometries across its five tests. Those numbers represent different
reactions, electronic observations and convergence targets.
[Klippenstein, Sect. II.D.3](https://arxiv.org/pdf/1610.00438#page=14)
[Puzzarini et al.](https://academic.oup.com/mnras/article/496/4/4298/5858008)
[NN-VRCTST, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12573747/#t2)
