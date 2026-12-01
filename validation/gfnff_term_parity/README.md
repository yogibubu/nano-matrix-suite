# GFN-FF termwise libxtb parity

The regression oracle in `tests/test_matrix_gfnff_libxtb_parity.py` freezes
energies, Cartesian gradients, resolved topology data, and parameters emitted
directly around the GFN-FF kernels in xTB commit `f7b16e3` (xTB 6.7.1,
GFN-FF 1.0.3).  It is deliberately stricter than comparing total energies:
errors in separate terms cannot cancel.

The fixtures cover all native nonperiodic families:

| Fixture | Certified families |
| --- | --- |
| `water.xyz` | dynamic-CN bonds, angles, bonded/nonbonded repulsion, EEQ/electrostatics, D3(BJ) two-body |
| `npf2h4.xyz` | improper torsion, terminal and neighbor-oriented H-bonds, X-bonds |
| ethane geometry frozen in the test | bonded ATM |
| `diphenylacetylene.xyz` | special C-triple-C torsion |

Energy and analytic-gradient comparisons use absolute tolerances of
`5e-15 Eh` and `2e-13 Eh/bohr`, respectively.

## Complete-calculator parity

The same water oracle is also assembled as one calculator-ready ARCHITECT
record and evaluated by the resident `GFNFFDynamicsRuntime`.  This test sums
the bond, valence, repulsion, EEQ/electrostatic, D3, and certified NCI layers
in a single energy/gradient call, then repeats the comparison through the
common MATRIX potential-session API.  Both paths retain the strict termwise
tolerances above; the EEQ charges are checked independently as well.

The runtime shares one persistent sparse neighbor list between the dynamic
bond, EEQ, and D3 coordination-number evaluations and never constructs a
dense atom-pair matrix.  A compiled artifact is exposed as calculator-ready
only when every required family is present, Gaussian bond references respond
to the instantaneous coordination numbers, and NCI coverage is explicitly
certified.

## Special-torsion defect in xTB 6.7.1

The released source cannot populate the special-torsion list: three places
index the neighbor-loop counter or the wrong center instead of the resolved
neighbor atom.  If more than one term existed, the energy loop would also
evaluate only the last record repeatedly.  Therefore unmodified libxtb emits
zero for this intended term.  The small patch in
`libxtb-6.7.1-special-torsion-fix.patch` repairs only those indices.  The
diphenylacetylene oracle was produced after applying that patch; the native
MATRIX kernel then matches its energy and gradient at the same strict
tolerances.

## Native discrepancy found by the oracle

The audit found that the MATRIX X-bond kernel omitted the `1e-12 bohr`
distance regularizer used by libxtb for the two X-containing distances.  This
was an approximately `8e-14 Eh` termwise error.  The kernel now reproduces the
reference regularization rather than weakening the parity tolerance.
