# BANE: Barrierless and Activated Network Evaluation

BANE is the public kinetics tool of nano-MATRIX. The existing
`matrix-kinetics` package owns all three branches:

| Branch | Physical problem | Scientific owner |
| --- | --- | --- |
| BANE-A | Activated reactions, SCT--SCTST and reaction-path tunnelling | `matrix_kinetics.tunneling_workflow` |
| BANE-B | Barrierless encounters and variational capture | `matrix_kinetics.vrc_cli` |
| BANE-N | Energy- or energy/angular-momentum-resolved reaction networks | `matrix_kinetics.master_equation` |

## Use

```sh
matrix bane A activated-request.json activated-result.json
matrix bane B capture-request.json capture-result.json
matrix bane N network.xyzin network-result.xyzin
```

The equivalent standalone command is `matrix-bane`. Both commands accept
lowercase branch letters. BANE appears in the desktop tool selector and
KeyMaker tool registry. Its window selects A, B or N and submits a prepared
request through the existing job runner. The selected scientific owner
retains input validation and numerical acceptance criteria. The router does
not acquire QM points or construct a second molecular Hamiltonian.

A uses the existing advanced-tunnelling JSON requests, including those in
`examples/kinetics/advanced_tunneling/`. B uses `matrix.vrc.request.v1`, as in
`examples/vrc_tst/oh_methanol/`. N uses the existing master-equation JSON or
`#MASTER_EQUATION` XYZIN input. Results are written separately from the input;
an XYZIN network result preserves the other molecular sections. Existing
`matrix kinetics` and `matrix-vrc-tst` commands remain supported.

## Shared molecular information

ORACLE supplies perception, symmetry and attachment sites; SMITH supplies
ESALC-I coordinates and geometry derivatives. ARCHITECT constructs ZAFF fields.
TRINITY and LOCK supply vibrational, large-amplitude and rotational states.
BANE-B supplies capture flux to BANE-N with its energy origin and statistical
weights. A capture coefficient is distinct from a product-formation
coefficient after collisional relaxation.

## Verified applications

The VRC paper retains the qualified source-surface methanol benchmark, rigid
water, CN plus ethylene and angular NH2 plus HBr capture. The network paper
contains matched CN plus ethylene solver comparisons and the NH2 plus HBr
nitrogen-bath study. Their data identify the interaction actually integrated.
The separately acquired MC-PDFT methanol field is not promoted to production
while its E/G and full capture-domain tests do not pass together.

Production calculations run on a verified compute host, with saved arrays and
checkpoints reused. Tool discovery and interface tests launch no electronic
jobs.
