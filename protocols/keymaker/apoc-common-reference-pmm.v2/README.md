# Common-reference electronic PMM, application version 2

Explicitly approved by the user on 24 December 2026: the electronic PMM reference
is the isolated solute or the solute in a declared polarizable continuum (PCM),
never a structural cluster representative. The indole application uses the
completed isolated-solute GDV calculation. No new electronic reference job,
trajectory, cluster selection or direct-control geometry is introduced.

The immutable sampling/grouping profile remains
`solution-anharmonic-ensemble-pmm.v1`. This versioned application records the
corrected electronic-reference and averaging procedure without modifying that
registered profile or the legacy GFN2 interface.

## Electronic evaluation: LINK and APOC

LINK exports one common native reference to APOC. The quantum geometry, orbitals,
retained roots and projected electrostatic operators are fixed for the entire
trajectory, independently of labels, representatives and cluster count. For the
isolated reference the solvent field is zero. A PCM-based application additionally
requires an explicit, consistent subtraction of its reference reaction field;
that alternative is not used or certified by the present vacuum campaign.

APOC evaluates the absolute external-field PMM matrix for each saved frame:

`H_PMM(i) = H_isolated + sum_A phi_A(i) Q_A`.

Rediagonalization precedes state assignment and energy differencing. All signed
couplings and declared roots enter this evaluation. The same approximate model
evaluates every sampled representative. Its energy at a representative is not
assumed equal to the independent accurate TDA or MC-DFT energy there.

Save the absolute per-frame energies, state vectors, source frame identities,
charge model, units and electronic-reference identity. Cache validity depends on
these physical inputs, not on the clustering. A different partition or number
of sampled representatives reuses the same cache. Replacing the electronic
reference, charges or trajectory requires a distinct cache.

## Cluster reduction: CYPHER

For a representative c_k, use the same absolute cache on both sides:

`E_corrected(i) = E_QM(c_k) + E_PMM(i) - E_PMM(c_k)`.

`matrix_cypher.electronic_ensemble.anchor_cached_electronic_values` consumes only
cached energies, labels, sampled representative indices, accurate anchor values
and physical frame probabilities. It calls no electronic backend or PMM evaluator.
Its output includes centroid-only and corrected means, conditional fluctuations
and population standard deviations within each cluster. These deviations are
not statistical errors on a mean. A new representative needs its accurate QM
anchor if absent, but no reevaluation of the existing absolute PMM cache.

The bare PMM Hamiltonian is identical for a frame regardless of its cluster.
The accurate representative changes only the composite energy origin through the
explicit difference above. This application concerns vertical excitation-energy
fluctuations; it does not infer a nuclear Hamiltonian, reaction-field response or
complete optical-operator transport from these scalar energy differences.

## Indole controls

Reuse the six current groups, all 4,000 frames, H20/jun-cc-pVTZ, eight singlet
roots and the twelve preselected native TDA controls. Those electronic jobs
continue with unchanged inputs and tolerances. Compare direct member-minus-
representative TDA changes with differences from the common PMM cache. Reports
carry the cache model and identity so different electronic references cannot be
mixed in a combined comparison. No coefficient is fitted to the control errors.
