# General LINK / KeyMaker scan continuation qualification

18 targeted tests passed on Oracle. The general LINK and KeyMaker command
interfaces produced identical prepared records. The molecular uracil control
verified scalar-coordinate covariance, native checkpoint/gradient reuse and
reproduction of the previously accepted BFGS update to 1.11e-16, with no new
QM calculation for the transfer/qualification itself.

The legacy model seed of the partially calculated Q=1.0 point was replaced
by the preceding point's BFGS seed, after replaying its already computed
accepted secant through LINK's existing update owner. The two completed native
Q=1.0 gradients and all checkpoints were retained. Future amplitudes inherit
the preceding point's accumulated matrix; current-point updates take priority
on ordinary restart. No default Gaussian runtime was changed.

The installed per-job MATRIX source is under
`/local/scratch/home/enzo/link-scan-continuation-20261229` on Oracle.
Select that release with MATRIX_HOME and its package source paths; other
running jobs retain their existing installation. The canonical source remains
the nano-MATRIX repository, not this runtime copy.

The historical atlas route-count test fails on unchanged HEAD (123 versus a
hard-coded 122) and on the new catalog (124). Its expectation was left untouched;
the independent catalog audit verifies all current hashes, ownership,
dependencies, route uniqueness and coverage. See baseline-atlas-check.log.
