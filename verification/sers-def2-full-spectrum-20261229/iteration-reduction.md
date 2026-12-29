# Retained-response preconditioning

User authorization: reduce the number of iterations of the running complete
def2-SVP spectrum, retaining all original products, physical settings and gates.

Reuse review: the registered TRINITY `electronic-spectrum` entry delegates to
`matrix_pyscf.retained_spectrum`, which already uses
`matrix_numerics.sternheimer.RecycledShiftedResponse`. Its least-residual
inverse retained original operator pairs but had only an orbital-gap diagonal
on the complement. `matrix_gfn2.optical_response.FullOpticalResponseModel`
already restores a fingerprint-bound positive A/B reduction, but exposed no
arbitrary-right-hand-side shifted inverse. `response_embedding` already owns
transition-isometry construction; its dense transition-space SVD is unsuitable
for a 20426-by-9606 map. Registry/CLI, response owners, architecture, engine and
benchmark searches found no existing factorized same-frame Casida inverse
preconditioner. The existing Hermitian spectral/BFGS inverses cannot be applied
to the non-Hermitian X/Y operator as if it were Hermitian.

Extend these owners: reuse the restored Cholesky/eigenvectors for an arbitrary
shifted inverse, use factorized occupied/virtual orbital overlap maps with
same-space and symmetry-sector containment gates, and use that inverse under
the existing exact-secant least-residual correction. The old 80-eV response
is only a preconditioner; the actual operator, all residuals, the spectrum and
independent native checks retain the complete 40852-variable X/Y space.

Reference: the original solver and durable original-product archive remain
available; its first 6-eV block used 45 additional products and ended at
0.06913595618 original-equation relative residual. Subsequent completed
products are retained. The source change adds optional arguments; the original
diagonal-preconditioned behavior remains the default.

Qualification uses independent dense block inverses, rotated orbital gauges,
exact secant identities, unchanged original-equation residuals and a comparison
of matrix-product counts. All numerical tests and production work run on
Oracle. The production acceleration must be judged by measured residuals and
product counts, not assumed from the toy test.

Qualification: 41 focused/reused-owner tests pass on Oracle. The independent
perturbed-Casida control takes 11 original products with the diagonal inverse
and 4 with the restored response inverse at the identical 1e-9 tolerance;
counts are recorded in `preconditioner-tests.xml`. The complex inverse uses
real BLAS/triangular factors directly, avoiding full matrix casts to complex
at each application. Source lint and diff whitespace checks pass.

Production resumes from 63 original action records, with an unchanged prefix
of indexed vector/product checksums and the same complete 40852 variables.
The first resumed global residual is 0.07163070911128797 at 3.7 eV. The prior
request and log, original block report, and pre-change index are preserved
alongside the new `request-preconditioned.json` and log. No SCF was started.
The isolated runtime additionally contains the existing GFN2 owner/native
extension and its APOC PMM dependency, without changing the installed default.

First production measurement: a separate read-only `electronic-spectrum`
audit of the 72-product snapshot reuses all original vector/product pairs,
without generating products or touching the running writer. After 9 new
products, the least-residual full-equation residual at the 3.7-eV anchor is
3.5339010767205957e-6 (previously 0.07163070911128797). The maximum over the
entire spectrum is still 0.05797184880370416, now at 6 eV. The laser residual
is 4.3590780043169185e-8. These are original-action archive residuals, not an
independent final native qualification; the latter remains mandatory.
See `preconditioner-audit-result.json` and the audit request for reproduction.
