import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pytest
from src.train import SimpleModel

@pytest.fixture
def trained_model():
    model = SimpleModel()
    X = ["hello", "badword"]
    y = [0, 1]
    model.train_model(X, y)
    return model

def test_prediction_output(trained_model):
    pred = trained_model.predict(["badword"])
    assert pred[0] == 1

def test_prediction_clean(trained_model):
    pred = trained_model.predict(["hello world"])
    assert pred[0] == 0
