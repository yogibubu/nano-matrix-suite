# Noncovalent interaction fitting protocol

The interaction taxonomy follows Alkorta, Elguero, and Frontera, *Crystals*
2020, 10, 180.  The implementation treats the following families through one
common contract: hydrogen, alkali, alkaline-earth, regium, spodium, triel,
tetrel, pnictogen, chalcogen, halogen, aerogen, cation-pi, anion/lone-pair-pi,
pi-pi, and orthogonal interactions.

## Reference calculations

For every interaction type, use chemically balanced donor/acceptor pairs with
at least three substituent classes (electron withdrawing, neutral, donating)
and at least three orientations.  For each pair:

1. optimize isolated monomers at PBE0-D4/def2-TZVPP;
2. sample a fixed-geometry dimer grid in separation, polar angle, and azimuth;
3. calculate counterpoise-corrected interaction energies and Cartesian forces
   at PBE0-D4/def2-TZVPP;
4. recompute selected minima and repulsive points at
   DLPNO-CCSD(T)/def2-TZVPP;
5. calculate CM5 charges and a Merz-Kollman ESP for every monomer and dimer
   geometry.

The grid must include the attractive region, the zero crossing, and a short
range repulsive region.  Dissociation curves are fitted only after subtracting
the separately fitted intramolecular and ordinary Exp-PE terms.

## CM5/XB and generalized response fit

For each geometry define the interaction response as

\[
\Delta q_i = q_i^{\rm CM5}(AB)-q_i^{\rm CM5}(A)-q_i^{\rm CM5}(B).
\]

Fit a charge-conserving pair response with independent polarization and
charge-transfer amplitudes.  The intrinsic synthon charge is obtained from
the isolated monomer; the response is applied only to physical charges.  For
H-bonds use the existing calibrated response map.  For the other families,
start with a single radial amplitude times the directional strength, then add
an angular channel only if cross-validation reduces the held-out CM5/ESP error.
Regularize amplitudes toward zero and impose zero net charge on each isolated
fragment unless the reference calculation explicitly contains an ion pair.

## ZAFF Exp-PE fit

Fit the residual interaction energy and forces simultaneously:

\[
E_{\rm res}=E_{\rm QC}^{\rm CP}-E_{\rm ordinary\ ExpPE}-E_{\rm fitted\ charge\ response}.
\]

Use an Exp-PE radial term multiplied by a fast directional kernel.  Fit radial
parameters first on the near-linear scan, then angular parameters on the full
orientation grid, and finally refit jointly with force weights.  Include
short-range repulsive points, minima, and long-range points in every fold.
Validate on held-out substituents, orientations, and competing H-bond/XB
motifs.  Reject a fit that improves energies but gives inconsistent forces or
violates fragment charge conservation.

The machine-readable entry point is
`matrix_chem.noncovalent_fitting_plan(kind)`; ZAFF accepts the resulting kind
names in its directional Exp-PE contract, while SENTINEL uses the same names
as Pareto descriptors.

## Production scope and deferred work

The production calculations use the H-bond and XB response and fitness terms.
The taxonomy and manifest generator do not activate any additional interaction
family in a production search by themselves.
