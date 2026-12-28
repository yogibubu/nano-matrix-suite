# SMITH: a priori symmetry of a reaction channel

Choose the **lowest common symmetry retained along the entire channel**, including
its saddle and path. Use that group as the maximum computational symmetry at
every point. A more symmetric endpoint must not restore additional operations
or separate irreducible blocks that are allowed to couple along the path.
For conventional H2CO -> H2 + CO this is **Cs**, including at the C2v minimum.
The common subgroup refers to conserved operations, not just a point-group name.

## Declarative input

Supply a chosen reference geometry (normally the saddle) followed by:

```text
#SMITH
task_regime = reaction_path
symmetry_group = Cs
```

`write_smith_build_sections_from_input` automatically requests missing ORACLE
chemical and transition-state contracts, then builds a complete symmetry-adapted
SMITH basis. Symmetrization is automatic for this regime. There is no manual
primitive list, manual H equivalence assignment, or post hoc coordinate switch.
The requested group is mandatory. Existing minimum-input behavior is retained.

The direct Python entry point is:

```python
from matrix_smith import write_reaction_path_build_sections_from_cartesian

definition = write_reaction_path_build_sections_from_cartesian(
    reference_xyz, frozen_contract_xyzin, symmetry_group="Cs",
)
```

The low-level TS builder still requires a valid ORACLE TS atlas: the high-level
workflow obtains it from ORACLE rather than bypassing that gate.

## Automatic Cs subgroup selection

When a planar higher-symmetry reference has several mirror operations, SMITH
prefers the molecular plane that fixes the individual atoms. For C2v H2CO the
other mirror exchanges H atoms and is not retained by the conventional channel.
The result must therefore have five A' coordinates and one A'' coordinate,
including when the physical reference geometry has C2v symmetry. If there is no
pointwise mirror, the existing first-compatible mirror choice is retained.

Freeze the resulting coordinate functions and transport them along the path.
Use `build_eckart_constrained_gic_chart` for their nonlinear realization with
simultaneous GIC/Eckart constraints. At nonstationary points the Hessian requires
the gradient times coordinate-curvature contribution; retaining only a rotated
Cartesian Hessian is a different surface approximation.

## H2CO numerical check

The public WHB2017 PES is evaluated on the same ten finite IRC geometries used
in the initial campaign. The automatic saddle-built SMITH Cs basis gives five
positive transverse modes at every point (minimum about 295.25 cm-1). Changing
Cartesian/B-derivative steps from 0.0002 to 0.0004 Angstrom changes the spectra
by at most 0.067 cm-1. No negative value is clipped or replaced.

The previous negative result used a hand-written CO/CH/HH chart and was not a
validation of the SMITH path construction. Its interpretation as evidence
against the internal-coordinate treatment has been withdrawn. The corrected
SMITH workflow, full contract, and new 2D/4D/6D local results are recorded in
`docs/reports/clary_applications_20261024/h2co_elimination_validation.json` and
`h2co_smith_cs_definition.json`. These remain finite-path and local Hamiltonian
checks; they are not completed molecular thermal rates.

## Automatic completion of reactive contact frames

At transfer saddles, a frozen fragment at one end of a contact can be atomic
or linear. Its own anchors may then fail to span the transverse directions.
ORACLE and SMITH use the same contact-frame algorithm in `matrix_chem`: search
within three edges of the declared topology/reactive-support graph while
excluding the opposite endpoint. Keep the complete local shell so symmetry
partners remain available. Distance-only arms do not seed this graph.

If the original contact frame is already regular, retain it. Otherwise supply
regular local angles and, when needed, regular dihedrals through the side-frame
anchors. Apply the existing angular-singularity threshold, reactive-zone
exclusions, exact-rank selection and SOOP validation. No element pattern,
atom-number pattern, fitted Hessian, laboratory axis, manual primitive list,
or Cartesian replacement determines this completion. ORACLE publishes every
new elementary measurement before SMITH binds the selected expressions.

Regression covers C3v H + CH4 and distinct synthetic C2v and Cs transfer
geometries (12, 9 and 6 internal coordinates). The latter are coordinate
construction tests, not PES stationary-point or kinetic validations. Separate
checks cover graph locality, near-collinear frames, cyclic support, rigid
rotation/translation, atom renumbering and nonlinear Eckart back-transformation.
A wholly linear local graph without a transverse anchor still fails closed;
this rule does not claim a regular nonlinear valence chart for every geometry.
