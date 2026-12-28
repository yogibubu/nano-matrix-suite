# Approved numerical verification controls and temperature consistency

The user separately approved increasing precision inside the verification
solvers and the finite-difference step of the spin-Hessian control, keeping
all physical acceptance thresholds and operational defaults unchanged.

The CALPGM matrix-free comparison now explicitly selects the existing adaptive
policy with dense crossover 1 (the original route) and relative iterative
tolerance 1e-11. The energy comparison and absolute 1e-6 MHz residual gate are
unchanged. The carbonyl control uses the independently verified 4e-4 bohr step;
its gradient, Hessian, stationary-orbital and restart acceptance bounds remain
unchanged. Both controls pass on Darwin arm64 and Linux x86_64 in the attached
reports. They are targeted controls, not complete-suite qualification.

The tetrahedral-iron discrepancy was reproduced on both platforms before any
change. Tightening SCC convergence alone left a force difference of 6.35e-10.
Inspection showed that the gapped DIIS route used zero-temperature occupations
inside SCC and requested-temperature occupations for the final properties,
whereas multipole Broyden retained the requested temperature. Overlap, core
Hamiltonian and AO symmetry representations independently agree to 2.4e-15.

An in-memory diagnostic retaining the target temperature in the existing
annealing selector reduces the force difference to 7.92e-14 and the energy
difference to 6.22e-15 hartree, within the original unchanged bounds. The user
explicitly authorized this runtime alignment after reviewing that result.
Gapped systems skip elevated-temperature annealing but retain the requested
temperature. The existing Fermi occupation owner already handles tails below
floating-point resolution. Small-gap annealing, formulas, gap threshold,
requested/default temperature and all convergence defaults remain unchanged.
The symmetry comparison requests 1e-12 energy and mixer precision internally.

The source-tree test bootstrap explicitly locates the existing mode-block
helpers. Nineteen controls pass without depending on another test module's
import order, as recorded in isolated-imports.xml.
