# Release-candidate clean-install validation

Date: 2026-09-22

## Isolation

- Artifact and virtual-environment root:
  `/tmp/nano-matrix-rc-validation.tr48Xy`
- Commands were executed outside the repository checkout.
- The validation interpreter's `sys.path` was asserted not to contain the
  nano-MATRIX repository.
- No editable MATRIX installations were used.

## Built artifacts

- 39 local MATRIX projects produced wheels successfully.
- Ten consolidation-critical projects produced source distributions:
  `matrix-core`, `matrix-chem`, `matrix-numerics`, `matrix-switch`,
  `matrix-apoc`, `matrix-epoc`, `matrix-oracle`, `matrix-smith`, `matrix-link`
  and `matrix-gui`.
- The two five-tool JSON schemas, EPOC scientific modules and the KEYMAKER
  owner pipeline were confirmed inside the built wheels.
- Every source distribution contains its `pyproject.toml`.
- SHA-256 identities for all 49 artifacts are recorded in
  `/tmp/nano-matrix-rc-validation.tr48Xy/artifact-sha256.txt`.

## Clean installation result

All 39 local wheels and their external dependencies installed into a new
Python 3.13 virtual environment.  `pip check` reports no broken requirements.
The installed copies of SWITCH, APOC, EPOC, ORACLE, SMITH, LINK and GUI were
confirmed to originate under the clean virtual environment rather than the
checkout.

## Installed-artifact acceptance probes

- SWITCH imports lazily: parsing SMILES does not import depiction or Pillow.
- The five readiness contracts load from the installed wheel, validate against
  their packaged schema and expose exactly SWITCH, ORACLE, SMITH, LINK and APOC.
- All five scientific packages advertise provider mode.
- A direct non-KEYMAKER five-tool plan request fails closed with
  `PermissionError`.
- The installed KEYMAKER pipeline prepares the canonical
  SWITCH -> ORACLE -> SMITH -> LINK route, assigns APOC as a LINK service and
  passes its dry run.
- The generated plan validates against the schema packaged in the wheel.
- Installed EPOC reproduces the frozen ellipsoidal CPCM energy and successfully
  evaluates ellipsoidal van der Waals confinement with a finite Hessian result.
- The installed CLI and GUI module entry points both accept `--help`.

## Conclusion

The release candidate is buildable and internally installable from artifacts;
its core consolidation contracts do not depend on the editable source tree.
This closes the packaging/isolation gate.  It does not waive the 36 scientific,
workflow and frozen-baseline failures recorded in the separate gate audit.

## Final ownership rebuild

After the scientific and ownership gates became fully green, all 39 wheels
were rebuilt from the final working tree into
`/tmp/nano-matrix-final-rc.Asp7Jq/wheelhouse` and installed together into a
fresh Python 3.13 environment outside the checkout.  `pip check`, CLI help and
GUI help pass.  The installed ARCHITECT wheel—not the source tree—passes all
four electronic-observable ownership combinations: ORACLE/ORACLE fallback,
APOC-CM5/ORACLE-Pauling, ORACLE-electronegativity/APOC-Mayer and APOC/APOC.
The wheel manifest, clean-install summary and SHA-256 inventory are retained
under `/tmp/nano-matrix-final-rc.Asp7Jq` for the local consolidation snapshot.
