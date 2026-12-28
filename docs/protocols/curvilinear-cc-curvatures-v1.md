# Coupled-cluster curvatures in revDSD curvilinear normal modes

Use the KeyMaker protocol `trinity-curvilinear-cc-curvatures.v1` and
`matrix_trinity.acquire_curvilinear_cc_curvatures` for new energy-based
diagonal coupled-cluster curvature acquisition in a frozen curvilinear
normal-mode basis. The executable protocol takes the back-transform and
electronic energy evaluators from the calling workflow, so both electronic
levels use the same displaced geometries. The evaluators can reuse points
from a matching electronic checkpoint.

All mode vectors and frequencies come from revDSD. The lower-level energy
stencil also uses revDSD. From Crisci and Barone, *Concordant Modes and
Beyond*, use equations 6–8 and Table 1 for the starting and adaptive step.
The initial characteristic lengths are 0.9, 2.0, 1.5, 3.0 and 0.8 bohr for
absolute frequencies separated by 800, 1500, 2800 and 3500 cm⁻¹. Use
0.3 bohr for imaginary modes with magnitude below 800 cm⁻¹. Use a nominal
energy precision of 10⁻⁷ hartree, Richardson target 0.05 and minimum
characteristic length 0.2 bohr.

Convert the normalized Cartesian tangent step to the input coordinate using
the tangent norm at the reference. Realize all finite displacements with
the nonlinear back-transform. Use revDSD at both shells to select the step
and correct the inner-shell coupled-cluster curvature. If the curvature sign
differs between electronic levels, evaluate the outer shell at coupled
cluster. Keep the directional slope and the provenance of both stencils.
Apply the resulting F1 and F2 through the reference-consistent composite
assembly protocol in the same frozen frame.

The original calibration was performed on rectilinear modes. To measure
transfer error, compare the hybrid correction with a two-shell coupled-cluster
calculation on the same curvilinear path. A comparison with a Cartesian
reference Hessian requires its gradient and the second derivative of the
back-transform. Previously acquired data retain their original stencil
provenance.

For direct replacement of F1 and diagonal F2 in a dimensionless frozen field,
use `matrix_trinity.assemble_curvilinear_cc_field`. The function checks the
coordinate normalization and passes the acquired derivatives and evidence to
the reference-consistent composite owner.

LINK normal-mode and SONIC energy-Hessian commands use rectilinear modes or
internal-coordinate basis vectors, respectively. Their fixed-step acquisition
rejects coupled-cluster energies and directs the caller to the curvilinear
owner. The KeyMaker Hessian command reaches the same LINK entry points.
Analytic-gradient Hessians, literature curvature retrieval and generic
potential scans retain their own protocols.
