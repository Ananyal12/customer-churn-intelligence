import json
import pandas as pd
import pytest
from churn.model import ARTIFACTS, load_model, predict, explain, validate_record
from churn.data import FEATURES

@pytest.fixture(scope="module")
def sample():
    return json.loads((ARTIFACTS / "examples.json").read_text())[0]

def test_prediction_and_explanation(sample):
    model = load_model()
    frame = pd.DataFrame([sample])
    p = predict(model, frame)
    assert 0 <= p[0] <= 1
    assert explain(model, frame).shape == (1, len(FEATURES))

def test_validation(sample):
    validate_record(sample)
    with pytest.raises(ValueError):
        validate_record({**sample, "tenure": -1})
    with pytest.raises(ValueError):
        validate_record({})

