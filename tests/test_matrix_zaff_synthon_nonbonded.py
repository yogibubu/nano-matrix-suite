from __future__ import annotations

import numpy as np

from matrix_zaff import (
    DiscreteSynthonTypeCatalog,
    DirectionalExpPETypeLibrary,
    DirectionalExpPETypeRule,
    FixedSynthonCM5Runtime,
    SynthonDescriptor,
    SynthonExpPELibrary,
    SynthonTypeThresholds,
    descriptors_from_atomic_synthons,
)


def _descriptor(z: int, charge: float, coordination: float) -> SynthonDescriptor:
    return SynthonDescriptor(
        z,
        (charge, coordination, 4.0, 0.75, 1.2, 0.4, 0.0, 0.0, 3.0, 1.0, 0.0),
    )


def test_complete_synthon_charge_is_discretized_once_by_threshold() -> None:
    thresholds = SynthonTypeThresholds(
        (0.10, 0.20, 0.20, 0.05, 0.20, 0.10, 0.10, 0.10, 0.20, 0.20, 0.20)
    )
    catalog = DiscreteSynthonTypeCatalog.fit(
        (
            _descriptor(6, -0.05, 3.0),
            _descriptor(6, 0.02, 3.1),
            _descriptor(6, 0.30, 3.0),
        ),
        thresholds,
    )
    assert len(catalog.prototypes) == 2
    np.testing.assert_array_equal(
        catalog.assign((_descriptor(6, 0.00, 3.05), _descriptor(6, 0.28, 3.0))),
        (0, 1),
    )


def test_synthon_descriptor_uses_intrinsic_covalent_coordination_only() -> None:
    class Synthons:
        natoms = 1
        Z = np.asarray([6])
        neighbors = ((),)

        def cna(self, _atom):
            return 99.0

        def electron_domains(self, _atom):
            return 4.0

        def polarizability(self, _atom):
            return 1.2

        def covalency(self, _atom):
            return 0.4

        def delocalization(self, _atom):
            return 0.0

        def strain(self, _atom):
            return 0.0

        def sigma_index(self, _atom):
            return 0.0

        def pi_index(self, _atom):
            return 0.0

        def pi_pi_index(self, _atom):
            return 0.0

    descriptor = descriptors_from_atomic_synthons(
        Synthons(), intrinsic_cm5_charges_e=(0.0,)
    )[0]
    assert descriptor.values[1] == 0.0


def test_synthon_type_pairs_resolve_precompiled_exppe_table() -> None:
    thresholds = SynthonTypeThresholds((0.1,) * 11)
    catalog = DiscreteSynthonTypeCatalog.fit(
        (_descriptor(6, 0.0, 3.0), _descriptor(8, -0.4, 1.0)),
        thresholds,
    )
    library = SynthonExpPELibrary(
        catalog,
        epsilon_kcal_per_mol=np.asarray([[0.1, 0.2], [0.2, 0.3]]),
        r_min_angstrom=np.asarray([[3.0, 2.8], [2.8, 2.6]]),
        alpha=np.asarray([[12.0, 14.0], [14.0, 16.0]]),
        source="test fit",
    )
    resolved = library.resolve(
        (_descriptor(6, 0.01, 3.0),),
        (_descriptor(8, -0.39, 1.0),),
    )
    assert resolved.epsilon_kcal_per_mol[0, 0] == 0.2
    assert resolved.alpha[0, 0] == 14.0


def test_hbond_cm5_response_cannot_change_fixed_synthon_types() -> None:
    class ChargeModel:
        intrinsic_charges_e = np.asarray([-0.4, 0.2, 0.2])

        def evaluate(self, _coordinates):
            return {"charges_e": np.asarray([-0.5, 0.25, 0.25])}

    runtime = FixedSynthonCM5Runtime(np.asarray([4, 2, 2]), ChargeModel())
    charge_result, types = runtime.evaluate(np.zeros((3, 3)))
    np.testing.assert_array_equal(types, (4, 2, 2))
    np.testing.assert_allclose(charge_result["charges_e"], (-0.5, 0.25, 0.25))


def test_synthon_catalog_and_populated_uff_prior_round_trip() -> None:
    thresholds = SynthonTypeThresholds((0.1,) * 11)
    catalog = DiscreteSynthonTypeCatalog.fit(
        (_descriptor(6, 0.0, 3.0), _descriptor(8, -0.4, 1.0)),
        thresholds,
    )
    restored_catalog = DiscreteSynthonTypeCatalog.from_record(catalog.to_record())
    assert restored_catalog == catalog

    library = SynthonExpPELibrary.from_uff_prior(catalog, version="test-1")
    restored = SynthonExpPELibrary.from_record(library.to_record())
    assert restored.version == "test-1"
    assert restored.source == library.source
    np.testing.assert_allclose(restored.epsilon_kcal_per_mol, library.epsilon_kcal_per_mol)
    np.testing.assert_allclose(restored.r_min_angstrom, library.r_min_angstrom)
    np.testing.assert_allclose(restored.alpha, library.alpha)


def test_directional_library_resolves_only_cross_fragment_contacts() -> None:
    library = DirectionalExpPETypeLibrary(
        rules=(
            DirectionalExpPETypeRule(
                kind="hydrogen_bond",
                anchor_type=8,
                contact_type=1,
                terminal_type=8,
                epsilon_kcal_per_mol=1.2,
                radial_scale_angstrom=1.9,
                alpha=12.0,
                angular_power=4,
            ),
        ),
        source="residual calibration test",
        type_namespace="atomic_number_test",
    )
    restored = DirectionalExpPETypeLibrary.from_record(library.to_record())
    contacts = restored.resolve_cross_fragment(
        candidate_types=(8, 1, 1),
        candidate_bonds=((0, 1), (0, 2)),
        environment_types=(8, 1, 1),
        environment_bonds=((0, 1), (0, 2)),
    )
    assert len(contacts.interactions) == 4
    assert all(
        interaction.contact_side != interaction.terminal_side
        for interaction in contacts.interactions
    )
