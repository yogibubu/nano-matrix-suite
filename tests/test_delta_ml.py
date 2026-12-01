import numpy as np


def test_delta_ml_combines_reference_and_residual_with_provenance():
    from matrix_smith import evaluate_delta_ml_residual

    result = evaluate_delta_ml_residual(
        1.0, np.asarray((1.0, 2.0)), 0.2, np.asarray((0.1, -0.1)),
        reference_model="ZAFF", qm_reference="CCSD(T)", dataset_id="set-01",
    )
    assert result.energy == 1.2
    np.testing.assert_allclose(result.gradient, (1.1, 1.9))
    assert result.provenance["reference_model"] == "ZAFF"


def test_delta_ml_record_is_serializable_and_versioned():
    from matrix_smith import DeltaMLRecord

    record = DeltaMLRecord("geom-1", "set-1", "ZAFF", "CCSD(T)", -1.0, -1.2, -0.2)
    payload = record.to_dict()
    assert payload["schema"] == "matrix.smith.delta_ml.record.v1"
    assert payload["residual_energy_hartree"] == -0.2
