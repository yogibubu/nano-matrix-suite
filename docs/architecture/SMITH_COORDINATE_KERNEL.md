# SMITH coordinate-kernel ownership

The temporary `matrix_trinity.coordinate_kernel` namespace has been removed. It mixed
SMITH coordinate kernels with unrelated fitting and command modules and had no
production consumers.

Primitive geometry, topology, Wilson B matrices and internal-coordinate
transformations remain in `matrix_smith.coordinate_kernel` until their individual
SMITH modules are renamed. MORPHEUS owns semiexperimental structural fitting.
TRINITY owns vibrational fields and exposes its fragment delta workflow as
`matrix_trinity.fragment_delta_correction`. No reverse SMITH-to-TRINITY
dependency is present.
