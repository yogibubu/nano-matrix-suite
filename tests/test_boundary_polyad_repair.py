"""Boundary repair admits strong saved contacts without promoting stretches."""

import numpy as np
from repair_formamide_boundary_polyads import missing_strong_partners


def test_only_open_order_one_contacts_are_admitted():
    selected = (0, 0, 1)
    other_selected = (1, 0, 1)
    allowed = (2, 1, 1)
    protected = (2, 2, 0)
    weak = (2, 0, 0)

    class SavedGenerator:
        def connected_column(self, state):
            assert state == selected
            return {other_selected: 2., allowed: 21., protected: 5., weak: .99}

    assert missing_strong_partners(
        SavedGenerator(), (selected, other_selected), np.array([1., 0.]), stretch_count=1,
    ) == {allowed: 21.}
    assert missing_strong_partners(
        SavedGenerator(), (selected, other_selected), np.array([1., 0.]),
        stretch_count=1, stretch_cap=2,
    ) == {allowed: 21., protected: 5.}
