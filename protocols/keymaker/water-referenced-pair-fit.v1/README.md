# Water-referenced selected contact pairs

KeyMaker owns the saved-data route `water-referenced-pair-fit.v1` and
ARCHITECT owns `matrix_architect.water_pair_fit.run_water_pair_fit`.
The CLI equivalent is:

```sh
architect fit-water-pair request.json --output fit.json
```

The request declares hartree/bohr units, a remote compute host, the positive
QM and unchanged MM water-dimer depths, selected site index, original pair
potential, immutable training/control identities, and the unchanged energy
and scan derivative of all other interactions. The target pair is obtained
by subtracting this remainder from the quantum interaction multiplied by
D_MM(WW)/D_QM(WW). The exact geometric Jacobian converts the scan derivative
to the selected site--site distance. Equilibrium distances remain quantum;
there is no water-derived distance translation.

Only the named cross pair is replaced. Its old potential is subtracted once,
and the host verifies it against the current published mixing rule before
applying the correction. Electrostatic charges, all unselected pairs and
water--water interactions are retained. The existing pyridine host supplies
the lone-pair coordinate and contracts its force back to physical atoms.
ZAFF owns the common radial scalar and Cartesian gradient.

`C2_inverse_distance` reuses ARCHITECT's conservative contact response and
ZAFF's piecewise analytic inverse-distance runtime. Retained E/G observations
alone determine its curvature jets; excluded E/G values are opened only for
qualification. The inherited C6 and zero asymptote are preserved. A virtual
charge site has zero inherited C6, with its correction decaying faster than
that order. The short-range domain is finite and extrapolation is rejected.

The existing constrained-linear and signed-radial owners are also available
for explicitly declared analytic supports. No support or observation roles
are changed silently after a failed qualification. Both energy and physical
scan-gradient errors must remain at most 1e-4 atomic units. The full composed
dimer requires an additional minimum/shape check; an effective selected
component is not equated with the complete intermolecular potential.

Before use, verify Cartesian finite differences, virtual-site pullback,
unchanged solvent parameters, composed radial minima and finite support.
A fit record cannot be loaded by the MD host when its controls failed or its
parameters changed. A radial contact qualification does not by itself
validate all solvent orientations or authorize a new MD production run.

The electronic acquisition is separate. The approved 29 December 2026 case
contains the original nine fixed radii and four additional training radii
per dimer, 1.675, 1.925, 2.425 and 3.85 A, followed by the separately
approved 1.7625 A point per dimer. Original controls remain excluded.
No extra electronic point is requested automatically by this fitter.
