# MORPHEUS 0.1.0rc10 integration candidate

MORPHEUS shares the repository `VERSION` with the unified nano-MATRIX candidate.
It retains semiexperimental structural refinement and its existing coordinate,
fit, covariance and input/output interfaces. Coordinate construction is owned
by SMITH; chemical perception is owned by ORACLE. The integration does not
introduce a new refinement algorithm or numerical acceptance threshold.

Use a new platform-specific release environment and the frozen dependency
constraints for qualification. Packaging and clean-install success alone do
not activate the release: consult
`docs/audit/reference/unified-20261228/status.json` for the integrated gate.
Preserve the previous operational environment, molecular inputs, fit outputs
and checkpoints until qualified cutover has completed.
