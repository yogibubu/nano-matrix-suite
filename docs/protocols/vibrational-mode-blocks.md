# Fixed vibrational mode blocks

`matrix_trinity.solve_mode_blocks` partitions a common GF modal frame into
fully coupled anharmonic blocks, isolated anharmonic modes, and harmonic modes.
The same interface works with rectilinear fields and the potential and kinetic
metric derivatives supplied by the curvilinear tools. The modal frame and
partition are fixed across the intended domain; a block is not a resonance
polyad and may contain several polyads or nonresonant interacting modes.

```python
from matrix_trinity import VibrationalModePartition, solve_mode_blocks

partition = VibrationalModePartition(
    mode_count=8,
    coupled_blocks=((0, 1), (2, 3)),
    diagonal_modes=(4, 5),
    harmonic_modes=(6, 7),
)
model = solve_mode_blocks(
    field, partition, coordinate_id="common-esalc-gf-frame",
    max_quanta=3, max_states_per_block=30000,
    solver_options={"resonance_policy": "intensity"},
)
configurations, energies_cm = model.states_below(
    3500., maximum_states=30000, maximum_frontier=100000,
)
property_model = model.properties(
    dipole_derivatives, coordinate_id="common-esalc-gf-frame",
)
# One local assigned eigenlevel per block, not one quantum per primitive mode.
source = configurations[source_index:source_index+1]
lower = configurations[energies_cm < energies_cm[source_index]]
initial = source.repeat(len(lower), axis=0)
rates_s_1 = property_model.emission_rates(initial, lower)
```

## Mechanical model and reduction

GF modalization is performed once using the complete input harmonic field and
equilibrium metric. All modes remain present. Cubic, quartic, first metric and
second metric tensors retain entries whose indices all belong to the same
anharmonic block. For an isolated diagonal mode, all tensor indices must equal
that mode. Harmonic modes retain their exact harmonic ladder. The scalar
pseudopotential contribution is counted once in the total zero-point energy.

Each anharmonic block uses the existing GVPT2 solver and its direct resonance
exclusions. Harmonic blocks are analytic. Product energies are sums of local
assigned energies. Product roots below a requested energy are generated with a
priority queue; neither a global product Hamiltonian nor its diagonalization is
needed. Roots beyond the supplied finite local bases are not extrapolated.
Resource limits raise an error rather than returning an incomplete catalog.

For a comparison with an archived finite reference,
`candidate_states_per_block` can supply one local occupation basis per entry
in `partition.blocks`. Each anharmonic local solver validates its ground state,
fundamentals, occupation limits and state budget. Harmonic blocks retain their
analytic ladders. Projecting the archived occupations into each block avoids
silently comparing different local resonance inventories; only the requested
product configurations are compared, without constructing their Cartesian
closure.

`model.diagnostics` reports retained/omitted nonzero coefficients and omitted
norms separately for each potential and metric tensor. These norms describe the
chosen approximation, not an error bound on a spectrum. For a real application,
compare selected merged blocks against the separated model. Use
`partition.merge(((1, 4), (4, 6)))` to promote the complete connected blocks
before evaluating the domain, including required interblock resonances.
No automatic coefficient threshold or molecular partition is introduced.

## Properties and perturbative order

Mechanical independence does not require an additive property surface.
Quadratic and cubic property derivatives may involve several mechanical
blocks. Local coordinate monomials are evaluated by the existing normalized
native PT2 property solver, including coherent local polyad rotations.
The amplitude orders of local factors are convolved through total order two.
A rank-k electrical derivative enters at order k-1. Untouched blocks contribute
orthogonality, so a cubic property can change at most three independent blocks.
Cold bands, hot bands, overtones and combination transitions use the same API.

An optional independent `property_partition` selects the retained quadratic and
cubic electrical derivatives. First derivatives remain present for every mode.
The default retains all supplied interblock electrical derivatives. The current
factorized interface accepts coordinate-property Taylor derivatives through
cubic order; momentum-dependent properties and higher Taylor ranks require
their own operator decomposition.

`moments` returns the three complex perturbative amplitude orders; they must be
summed coherently before squaring. `emission_rates` uses the sum over supplied
property components and the common product energy difference. For electric
dipole emission, supply the three Cartesian components in atomic units.

## Symmetry, identity and reuse

Real non-Abelian actions may mix modes inside a coupled block. Whole equivalent
blocks may be permuted. A harmonic subspace may rotate internally. A partition
which breaks a supplied symmetry is rejected; merge the affected blocks.
The independent property partition is checked against the same actions.

`VibrationalModePartition.from_common_blocks` reuses an existing sequence of
`vibronic_common_basis.CommonCoordinateBlock` declarations. Mode numbers must
already identify the same common modal coordinates; this adapter does not
transport different electronic-state normal frames by matching indices.

`model.model_id` includes the fixed partition, retained tensors, finite local
states and coherent polyad data. `property_model.property_id` additionally
includes the actual retained property derivatives. Validate this property ID
before reusing acquired transition probabilities. A shared `coordinate_id`
alone is insufficient to reuse rates after changing the block approximation.
Numerical local results are read-only and reusable local moments are bounded
and protected against concurrent cache access.

## Numerical checks

`tests/test_mode_blocks.py` compares selected energies and all complex amplitude
orders with the complete existing solver for exactly the same retained
Hamiltonian, using both rectilinear and curvilinear kinetic terms. Additional
checks cover independent electrical selection, mixed-block derivatives, exact
Fermi polyads, complex phases, non-Abelian actions, block permutations, fixed
merging, product enumeration, resource caps, model identities and a 20-mode
harmonic product with analytic hot emission rates. The existing native-property
and common-coordinate vibronic suites are also included. This numerical
qualification precedes choosing the partition for a real molecule.

## Blocks after the full perturbative transformation

`matrix_trinity.effective_mode_blocks.solve_vacuum_dressed_mode_blocks`
implements a distinct approximation when raw Taylor masking drops important
virtual-environment contributions. It constructs the full GVPT2 effective
operator from all potential and metric tensors, then defines each local block
by its matrix elements with every external block in its harmonic vacuum,
subtracting the common vacuum energy once. The model neglects connected
interblock terms of the effective Hamiltonian. All virtual modes participate
in the local dressing; no empirical frequency correction is added.

Coupled blocks retain the same accepted GDV contacts and intrapolyad weak 1:1
closure as the full solver. Diagonal blocks retain only local occupation
dependence. Harmonic members have a linear ladder at their field-derived
vacuum-dressed gap. This harmonic tier differs from the raw-frequency tier
of `solve_mode_blocks`; they must not be interchanged silently. Finite local
bases, matrix-storage and coherent-pair limits are explicit. No global product
basis is constructed. The optional `moments` interface requires the full
effective-property provider in the same modal gauge, including mechanical
virtual paths and all mixed electrical derivatives. It expands only selected
product columns, within a finite pair allowance.

The real benzonitrile replay uses a physical ESALC-I internal chart and
transforms the potential, metric, density scalar and both M/M+E dipoles.
Second/third-order common-gauge transport recovers the archived tensors to
roundoff. In particular, a reference-linear M dipole acquires nonzero internal
curvature derivatives. Setting them to zero would change the comparison.
The certified original operator is reused after the round trip, avoiding
roundoff metric residuals changing the cold-remainder branch.

On the 123-state, 130-transition domain, a principal 16-mode group gives
accurate C-H profiles while allowing larger errors on weak lines. Merging
connected diagonal contributions until every gap differs by at most 5 cm^-1
gives a 24-mode group, eight diagonal modes and one dressed harmonic mode.
The maximum gap error is 4.107 cm^-1 and M+E profile L1 errors are below 0.012%.
This is a working bounded-domain partition, not a full-cascade speedup.
Fresh full-field property preparation remains an explicit cost. The existing
3507-state cascade is not restarted or assigned new probabilities without an
occupied-bath audit.

Reproduction and quantitative records are in
`benchmarks/mode_blocks/prepare_internal.py`, `restore_reference_gauge.py`,
`qualify_effective.py`, and
`docs/reports/benzonitrile_mode_blocks_20261025/report.txt`.

## Occupied bath and reusable contractions

The effective-block solver accepts a `workspace` dictionary, reused only with
the same immutable field object and screening thresholds. It retains modalized
tensors, diagonal and second-order contractions across partition searches.
Candidate pairs are indexed by common residual occupations instead of scanning
all pairs. Reuse preserves GDV screening and weak intrapolyad 1:1 closure.

`matrix_trinity.occupation_diagonal.build_occupation_diagonal` extracts the
quadratic occupation dependence from the complete effective operator, including
all potential and kinetic contributions. Independent occupation rows above
degree two are mandatory: a nonpolynomial operator or threshold artifact that
fails the requested tolerance rejects the compact representation. Qualification
is limited to the supplied occupations; extrapolation needs further checks.
The coefficients require O(N^2) storage. `interblock_energies` returns connected
terms without merging resonant bases. In mixed local eigenstates these terms
must be contracted with the complex columns; assigned root indices are not
primitive occupations. The dipole still requires its full effective provider.

For benzonitrile the documented primitive q<=3, 3500 cm^-1 catalog contains
3507 states and 9437 primitive one-quantum edges. On 65 independent occupations,
the compact diagonal agrees with direct contractions within 3.5e-12 cm^-1.
The coefficients occupy 8976 bytes. Omitting diagonal interactions between the
24/8/1 groups shifts primitive edges by up to 38.06 cm^-1 (99th percentile
17.76 cm^-1). Retaining these terms is inexpensive and avoids enlarging a
resonant block solely for diagonal occupation shifts. These are primitive-domain
diagnostics, not population-weighted errors in the archived resonant cascade.
No archived cascade population or rate has been changed.

The matched old/new fixed-partition check reproduces energies, complex moments,
rates and profiles exactly. A warm repeated solve takes about 0.027 s versus
about 9 s for a fresh solve. The small bounded basis does not show a cold-start
speedup; the measured benefit is reuse during partition searches. See
`occupation_audit/` and `optimized_effective/` in the numerical report directory,
reproduced by `audit_occupations.py` and `benchmark_effective_reuse.py`.

The full five-merge search also reproduces its previous merge history and all
spectroscopic arrays exactly: operator reuse reduces its measured cost from
51.00 to 10.29 s. `interblock_matrix_elements` contracts selected occupation
corrections through local polyad columns, retaining induced off-diagonal terms.

On the original 123-state support, diagonal completion of the smaller 16-mode
principal group reveals nine spectator-dependent 1:1 contacts in its three
separate two-mode groups. Evaluating these intragroup contacts with the full
occupation-indexed operator reproduces the complete selected Hamiltonian within
2.8e-12 cm^-1 and its eigenvalues within 6e-12 cm^-1. No mode-changing contact
across declared groups is added. This yields an operational alternative to
merging into 24 modes: keep inexpensive connected diagonal terms and condition
small local resonance matrices on spectator occupations. The selected dense
matrix in `qualify_diagonal_completion.py` is only a finite correctness control;
production can query the existing occupation-indexed operator and selected
column contractions. It does not qualify new cascade probabilities.

## Full finite-cascade verification

The 123-state result is not sufficient to discard intergroup resonances over
the complete q<=3 cascade catalog. On all 3507 states, the 16-mode principal
group has 1108 accepted resonance edges crossing its mechanical mode groups.
These contacts are retained as sparse, occupation-conditioned bridges between
local groups. Their union is not diagonalized as one 33-mode product space:
the archived state-resonance components have maximum dimension 67. Rejecting
all such bridges changes branching probabilities substantially. Keeping all
contacts accepted by the existing GDV policy reproduces the full finite
operator. This is a grouped operator representation with sparse resonant
interactions, not an independent-group approximation to the entire cascade.

The harmonic tier must also be qualified on the intended occupation range.
Mode 8 reaches n>=2 in the cascade and is promoted to the diagonal tier. A
singleton confined to n<=1 on the complete catalog, mode 28 here, supplies the
harmonic self-ladder without loss on this finite domain. This classification
must be reconsidered when extending the energy/quanta cutoff.

`verify_cascade_probabilities.py` restores complex bare dipoles from qualified
checkpoints and reprojects them coherently. It rejects incomplete property rows
rather than substituting zeros. All 306 acquired sources (275795 transitions)
are checked against their saved full-reference probabilities. A full finite-
operator identity certificate additionally covers unacquired pairs without
claiming numerical reference values for them. `replay_verified_cascade.py`
reruns the deterministic resolved cooling cascade when authorized; missing
source columns remain explicit absorbing boundaries. No electronic calculation
or new native property acquisition is needed. Self-contained compact inputs,
reports and reproduction commands are in the benzonitrile numerical report.
