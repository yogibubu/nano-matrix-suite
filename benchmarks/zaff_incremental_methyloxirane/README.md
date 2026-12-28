# Incremental ZAFF in individual internal coordinates

ZAFF (Zoomable Asymptotically-correct Force Fields) fits the anchored
one-coordinate potentials first. Two-coordinate cuts supply residual
interactions after subtraction of those one-coordinate terms.
Three-coordinate cuts then supply the residual after subtraction of all
one- and two-coordinate contributions. Lower-order coefficients stay fixed.

The runtime retains every physical coordinate individually. Explicit
coordinate permutations tie coefficients in complete interaction orbits.
Neighboring and opposite pairs can retain different coupling parameters.
The fit uses inverse-distance powers for distances, powers of centered
cosines for angles, and integer Fourier harmonics for torsions.
Radial coupling terms include declared dissociation switches continuous
through four derivatives. Energies, gradients, Hessians and derivatives
through fourth order use the same coefficients. Evaluation is restricted
to the declared acquired coordinate intervals.

KeyMaker executes a request with the registered
zaff-incremental-internal.v1 protocol.

    python -m matrix_gui.keymaker_cli --zaff-incremental-fit results/request.json

The request provides the individual coordinate definitions and units,
permutation generators, fixed fit and independent control tables, source
fingerprint, point and parameter budgets, and control tolerances.
The output is written only after all control gates pass. It can be loaded
with the IncrementalPotential.from_dict method using result["potential"].

## Oracle molecular verification

The molecular case uses six individual C–H distances of R-methyloxirane.
The source is the archived B3LYP/6-31G(d) curvilinear quartic, with
diagonal inverse-distance profiles preserving its local derivatives.
The sample tables are evaluations of that existing molecular model.
The test quantifies the accuracy of its incremental representation.

The fit has 36 one-coordinate, 225 two-coordinate and 400
three-coordinate parameters. It uses 7649 fit samples and 163 independent
control samples. The largest control errors are 1.60e-10 hartree in energy
(3.52e-5 cm^-1) and 1.34e-8 hartree/angstrom in the gradient.
The largest mixed curvature is 0.0122991345 hartree/angstrom^2 in the
source and 0.0122991420 in the fit. Serialization reproduces the
evaluated energies exactly at the recorded precision.

A finite SMITH displacement check confirms that these variables are the
individual distances in angstrom, with maximum identity error 2.34e-10.
The archived reference has point group C1. Its six C–H coordinates
therefore retain distinct parameters. Exact sharing and preserved
couplings are verified independently by symmetric two-coordinate and
cyclic four-coordinate regression cases.

The verify.py program regenerates the sample tables and molecular report
on Oracle from the archived input NPZ. The portable request, fitted
potential, coordinate-identity check and summary are in results/.
