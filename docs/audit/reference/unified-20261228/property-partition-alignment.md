# Shared virtual Fermi partition for property calculations

## Authorization and retained reference

On 28 December 2026 the user authorized passing the same declared virtual
Fermi partition to explicit signed-mode properties as to reduced/native
properties. The existing partition owner is
`matrix_trinity.reduced_resonant_transitions.PairReducedField.internal`;
`matrix_trinity.gvpt2_operator.property_fermi_partition` continues to select
patterns from the declared Hamiltonian profile. Both owners are unchanged.

The retained signed-mode implementation passed 13 baseline tests on Mac Studio
before modification (`property-partition-baseline.xml`). The earlier isolated
comparison found that direct finite-root exclusions reached signed-mode sums,
but selected partners beyond that finite root catalog did not. The reduced
and native paths already received those partners.

## General implementation

`SignedModeField` accepts the existing partition owner for the same harmonic
frequencies. Its direct-pair exclusions are unchanged; additional virtual
queries delegate to the retained owner, including its occupation-dependent
cubic amplitude test. The spectroscopy entry point reuses one reduced-field
instance for that selector and the reduced-property route. With no declared
virtual shifts, signed-mode evaluation retains its original independent path.

Only partition membership is shared. Explicit q/p word sums still calculate
the signed-mode transition moments; they do not call reduced or native
property contractions. The new regression explicitly forbids such delegation.
A change of the result/partition also invalidates the signed-mode field and
property caches, as already done for the reduced route.

No energy, wavefunction, resonance, denominator or property tolerance changes.
No electronic points are acquired and no molecular spectrum is certified by
this operator-level comparison alone.

## Numerical controls

The tests compare order-resolved signed-mode, reduced and native moments with
and without kinetic derivatives, for coordinate and momentum properties, cold
and occupied initial states, reciprocal exclusions, and virtual partners beyond
the root catalog. They retain the existing 2e-11/2e-10 comparison tolerances.

The previously retained profile test used a symmetric three-index cubic
coefficient of 0.8 cm-1 while expecting selection at the unchanged Martin
criterion. That coefficient does not select the channel. The test now retains
that same field with the correct empty partition and additionally exercises
1.6 cm-1, which selects it. No selection threshold or production field changes.
The isolated even-resonance test now declares its existing benchmark import
path itself, rather than relying on another test to modify global imports.

`property-partition-cache.xml` checks changed partitions with an identical
finite-root mask. `property-partition-explicit.xml` and
`property-partition-explicit-linux.xml` each record 16 passed pure-Python and
interface controls on Darwin arm64 and Linux x86_64, respectively. The expanded
three-route regression is recorded separately in `property-partition-expanded.xml`.

The expanded run contains 83 tests: 82 passed and one retained exact-resonance
assertion failed. All 11 virtual-partition and 14 signed-mode tests passed,
as did all native-property tests. The same assertion fails with the two
unmodified source files from commit `7873f6f27` in an isolated baseline package
(`exact-resonance-retained-baseline.xml`); its maximum difference is the same
4.41941738e-6 already recorded in the earlier full regression.

`exact-resonance-direction-diagnostic.json` locates that retained failure:
the analytic correction is included in the test expectation for the forward
transition, but not for its reverse. The code gives identical forward/reverse
coordinate moments, including the second-order value 0.00310022129376477;
the reverse expectation instead uses the generic value 0.00310464071114718.
This assertion is outside the authorized partition correction and remains
unchanged. The full-release gate stays open.

Eight independently evaluated synthetic cases, stored in
`property-partition-values.json`, give a maximum signed/reduced difference of
4.44089210e-16. In the selected non-kinetic coordinate case, the second-order
term changes from -1.46993872321 with the retained finite-root mask alone to
5.10191312630e-8 with the declared virtual partition, matching the reduced
reference. The native agreement is checked independently in the pytest run.

## Authorized reverse-test correction and final verification

The user subsequently authorized correcting only the reverse-transition test
expectation and adding an explicit Hermiticity assertion. The reverse now
receives the conjugate of the same analytic remainder used for the forward
transition, at the unchanged absolute tolerance 3e-12; the new Hermiticity
assertion additionally uses zero relative tolerance. All scientific sources
remain byte-identical to commit `b3646c083`, as recorded in
`property-hermiticity-sources.json`.

The corrected isolated test also passes on the retained pre-alignment source
package (`exact-resonance-corrected-retained-baseline.xml`). The 21-test
reduced/signed control group passes on both Mac Studio and Oracle. The final
expanded Mac Studio run passes all 83 tests, including native properties,
coordinate-gauge controls, cold sampling and frozen CRP replay
(`property-partition-final.xml`). Earlier failed reports remain preserved as
superseded evidence. This closes the authorized operator/partition and test
corrections; the overall unified-release qualification remains separate.
