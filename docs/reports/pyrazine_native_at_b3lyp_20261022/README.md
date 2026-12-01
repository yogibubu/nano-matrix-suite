# Native TDA-xTB curvature at the B3LYP S1 minimum

Calculated on Mac Studio with the existing native library. No geometry
optimization, parametrization or production code change is made. The GDV
minimum is mapped into the native atom order and aligned by a proper
mass-weighted rotation. The tracked GDV nu10a Cartesian displacement has
native-reference mode overlap .99999827. The same Cartesian direction is
used at both geometries. APOC cross-AO transition-density scores identify
the native n-pi* root at displaced geometries; minimum scores at the B3LYP
geometry are about .987. The selected native root changes from index 1 to
index 2 there; retaining the physical state rather than the root index is
essential. Its native gradient maximum is .0988 Ha/bohr, so this is not a
native stationary geometry.

Calculator defaults are retained, as requested. The complete analytic
Hessian attempt rejects the default-SCF state at the mixed-Fock coherence
check (primal mismatch 3.34e-7). That log is preserved as run.log. No guard
is bypassed and no tighter SCF tolerance is used. directional.py instead
uses central differences of analytic gradients at Cartesian steps .02,
.01 and .005 bohr, with a fresh calculator at every point. It accesses
only the first response, not the mixed derivative. Energy second
differences are retained as an independent, less precise control.

Native minimum: 749.07/749.01/748.99 cm^-1 from gradient differences.
B3LYP minimum: 719.10/719.04/719.02 cm^-1. The same direction has
B3LYP analytic frequency 376.286944 cm^-1. Native response therefore
remains substantially too stiff on the DFT geometry. The geometry change
accounts for only about 30 cm^-1 of the original difference.

The native gradient is nonzero at the B3LYP minimum. These are directional
curvature diagnostics, not native normal-mode frequencies at a minimum.
A full native analytic Hessian or eigenvector assignment at the DFT
geometry is not claimed. No claim is made about which individual response
term is responsible; that would require a separate kernel decomposition.

Files: input.npz/input.json, prepare.py (mapping), run.py (analytic attempt),
directional.py, raw logs, directional_summary.json, comparison.json.
