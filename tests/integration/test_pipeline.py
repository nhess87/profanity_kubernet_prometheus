import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pytest
from src.train import SimpleModel

@pytest.fixture
def sample_data():
    X = ["hello", "badword", "f*ck", "good morning"]
    y = [0, 1, 1, 0]
    return X, y

def test_pipeline_end_to_end(tmp_path, sample_data):
    X, y = sample_data
    model = SimpleModel()
    
    # Train model
    model.train_model(X, y)
    
    # Predict before saving
    preds_before = model.predict(["badword", "hello"])
    assert preds_before[0] == 1
    assert preds_before[1] == 0
    
    # Save model
    save_path = tmp_path / "model.joblib"
    model.save_model(save_path)
    assert os.path.exists(save_path)
    
    # Load model
    loaded_pipeline = SimpleModel.load_model(save_path)
    preds_after = loaded_pipeline.predict(["badword", "hello"])
    
    # Predictions should match
    assert (preds_before == preds_after).all()
