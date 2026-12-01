from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def test_frozen_ring_topology_supports_python_cycle_basis(monkeypatch) -> None:
    from matrix_chem.topology import cycle_basis
    from matrix_smith.runtime.gicforge_python import _gicforge_topology_context

    monkeypatch.setattr(
        cycle_basis,
        "native_topology_backend",
        lambda _size: SimpleNamespace(accelerated=False),
    )
    angles = np.arange(6, dtype=float) * (2.0 * np.pi / 6.0)
    coordinates = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))
    bonds = tuple((index, (index + 1) % 6) for index in range(6))

    graph, rings, _aromatic = _gicforge_topology_context(
        ("C",) * 6,
        (6,) * 6,
        coordinates,
        topology_bonds=bonds,
    )

    assert graph.neighbors(0) == (1, 5)
    assert len(rings) == 1
    assert tuple(rings.rings[0].atoms) == (0, 1, 2, 3, 4, 5)
