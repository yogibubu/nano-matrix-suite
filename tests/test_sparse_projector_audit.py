"""The local audit must retain product fill outside its input supports."""

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gfn2.sparse_projector_audit import audit_sparse_projector


def test_sparse_commutator_detects_off_domain_product_fill():
    state = SimpleNamespace(
        size=3, occupied_orbitals=1,
        projector_rows=np.asarray((0, 1, 2, 2)),
        projector_columns=np.asarray((0, 1, 1, 2)),
        projector_values=np.asarray((1.0, 0.5, 0.25, 0.5)),
        fock_rows=np.asarray((0, 1, 1, 2)),
        fock_columns=np.asarray((0, 0, 1, 2)),
        fock_values=np.asarray((0.1, 0.4, 0.2, 0.3)),
        truncation_bound=0.0,
    )
    audit = audit_sparse_projector(state)
    p = np.asarray(((1.0, 0.0, 0.0),
                    (0.0, 0.5, 0.25),
                    (0.0, 0.25, 0.5)))
    f = np.asarray(((0.1, 0.4, 0.0),
                    (0.4, 0.2, 0.0),
                    (0.0, 0.0, 0.3)))
    assert audit.commutator[0, 2] == pytest.approx(0.1)
    assert np.allclose(audit.commutator.toarray(), f @ p - p @ f)
    assert audit.maximum_idempotency_error == pytest.approx(
        np.max(abs(p @ p - p))
    )


def test_sparse_audit_rejects_invalid_truncation_bound():
    state = SimpleNamespace(
        size=1, occupied_orbitals=1,
        projector_rows=np.asarray((0,)), projector_columns=np.asarray((0,)),
        projector_values=np.asarray((1.0,)),
        fock_rows=np.asarray((0,)), fock_columns=np.asarray((0,)),
        fock_values=np.asarray((1.0,)), truncation_bound=np.nan,
    )
    with pytest.raises(ValueError, match="truncation bound"):
        audit_sparse_projector(state)
