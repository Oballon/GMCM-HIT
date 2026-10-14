"""Validation contract for the final 30-row Attachment 3 CSV."""

from __future__ import annotations

import numpy as np
import pytest

from q2.infer_attachment3 import validate_prediction


def valid_prediction(rows: int = 30) -> dict:
    probabilities = np.full((rows, 3), 1.0 / 3.0)
    return {
        "sample_id": ["%02d" % index for index in range(1, rows + 1)],
        "probabilities": probabilities,
        "regression_prediction": np.linspace(-2.0, 2.0, rows),
        "observed_rate": np.ones((rows, 3)),
    }


def test_attachment3_prediction_contract_accepts_valid_output():
    validate_prediction(valid_prediction())


@pytest.mark.parametrize("field", ["probabilities", "regression_prediction", "observed_rate"])
def test_attachment3_prediction_contract_rejects_nonfinite_values(field: str):
    prediction = valid_prediction()
    prediction[field] = np.asarray(prediction[field]).copy()
    prediction[field].flat[0] = np.nan
    with pytest.raises(ValueError):
        validate_prediction(prediction)


def test_attachment3_prediction_contract_rejects_wrong_id_order():
    prediction = valid_prediction()
    prediction["sample_id"][0], prediction["sample_id"][1] = (
        prediction["sample_id"][1],
        prediction["sample_id"][0],
    )
    with pytest.raises(ValueError, match="ordered"):
        validate_prediction(prediction)
