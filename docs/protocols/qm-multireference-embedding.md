# Native multireference embedding

KeyMaker protocol: `qm-multireference-embedding.v1`.
Executable owner: `matrix_qm.multireference_embedding_workflow`.
Gaussian adapters: `matrix_gaussian.jobs`, `scf_checkpoint` and
`multiconfigurational`. Active-space transfer and state matching belong to
`matrix_apoc.multiconfigurational_embedding`.

```sh
matrix-keymaker --mc-embedding request.json --mc-embedding-output result.json
```

The request schema is `matrix.qm.multireference_embedding_request.v1`.
Supply one molecule's qualified vacuum reference: state exports, carrier
FCHK, source fingerprints and a result with previously qualified state
labels. Embedding cases supply their unchanged geometry/basis/outer-charge
templates and independent output directories. CAS, state weights, atom map,
native HF/MC routes, link substitutions, resources and overlap gates are
explicit. The current native state reader requires pure singlets.

Each case depends only on that molecule's vacuum reference. Failure of an
unrelated molecule cannot hold this queue. One HF/projection preparation may
overlap one MC calculation; the native launches retain explicit thread and
memory limits and pass the resource admission gate. Failure of an individual
embedding case is recorded without suppressing later independent cases.

Gaussian performs all electronic solves. APOC uses AO integrals, signed
convention conversion, rigid AO rotation and CI contractions of saved states.
It preserves the projected solute active subspace and qualifies the complete
orbital metric. The transfer to the native checkpoint uses the existing
float64 Gaussian binary-array interface. A binary round-trip gate avoids
relying on a rounded text representation of the orbital coefficients.

Completed native stages and qualified prepared checkpoints are reused.
Partial native jobs are preserved and reported for explicit continuation;
the queue does not silently restart them. State assignments use transition
density overlaps and assignment margins. Existing vacuum labels are recovered
from their qualified result before comparison with embedded states.

The queue never selects a new functional, active space, basis, electronic
solver, state weight or convergence threshold. Requested native routes remain
subject to the standard Gaussian route policy. Spectral properties, solvent
ensemble averaging and statistical convergence retain their own KeyMaker
protocols.
