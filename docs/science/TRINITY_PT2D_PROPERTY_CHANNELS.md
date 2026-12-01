# PT2D property channels on the ESALC-I/ESALC-C stencil

The force-field acquisition and the electronic-property acquisition share the
same equilibrium geometry, normal-mode vectors, and single-mode displacements.
The Hessian is the expensive electronic input. Each property backend may supply
an analytic Cartesian response tensor at those points; TRINITY differentiates
the response along the frozen normal modes. The ESALC-I branch additionally
transforms through its nonlinear Eckart chart and analytic Wilson metric;
ESALC-C keeps the Cartesian Coriolis terms. Both branches use the same
symmetry-certified `-delta` to `+delta` electronic-point reuse.

The GDV `l717.F` property table (lines 140–225 in the local source) identifies:

| Observable | Required response | Components | PT2D treatment |
| --- | --- | ---: | --- |
| IR | electric dipole and its derivatives | 3 | Implemented through second-order moments and polyad eigenvectors |
| Static Raman | polarizability and its derivatives | 6 | Implemented in TRINITY; optional KeyMaker gradient provider |
| VCD | electric and magnetic transition dipoles | 3 + 3 | Magnetic response needs its own momentum/phase convention |
| Dynamic Raman | frequency-dependent polarizability | 9 per incident frequency | Requires frequency-labelled complex response records |
| ROA | frequency-dependent polarizability, optical rotation, and electric-dipole–quadrupole polarizability | 9 + 9 + 18 per incident frequency | Requires consistent gauge, incident frequency, and scattering geometry |

`l717.F`'s `UpPolyad` maintains the sparse resonance graph and its connected
blocks; `AnhTrMom` constructs property transition moments in the perturbative
state basis and applies `PVarProj` with the eigenvectors of those blocks.
TRINITY likewise stores accepted coupling edges, finds connected components,
and diagonalizes only their local Hamiltonians. Its `sonic_gvpt2_spectrum`
already projects IR and Raman moments with the corresponding eigenvectors.
`mix_sonic_polyad_property_moments` exposes that same block-wise projection
for real or complex property tensors with arbitrary component and incident-
frequency axes, without constructing a global property mixing product.
Every later channel must use those *same* selected polyads,
including the Fermi-connected partners, before converting moments to spectral
strengths. Resonance selection is a property of the vibrational Hamiltonian,
not a separate filter for each observable.

The magnetic-dipole derivative layout in `l717.F` contains `N^2` and
`N*NT2` terms rather than the symmetric `NT2` and `NT3` of an ordinary
coordinate property. This reflects momentum-dependent operators. The current
TRINITY `SonicPropertyDerivatives` Taylor surface therefore cannot be reused
unchanged for VCD. Its magnetic operator contractions must be added to the
perturbative basis before the shared polyad projection. Likewise, static and
frequency-dependent Raman/ROA must retain their distinct tensor dimensions
and the incident-frequency index throughout acquisition and mixing.

The existing `trinity-esalci-gvpt2-ir-smith-metric-eckart.v5` KeyMaker manifest
remains the approved IR protocol. A protocol that advertises VCD or ROA must
have a new version and must validate phase, gauge/origin behavior, incident
frequency, scattering geometry, and an independent numerical example before
those intensities are exposed as calculated results. Merely accepting 9- or
18-component derivative tensors is not a VCD/ROA implementation.
