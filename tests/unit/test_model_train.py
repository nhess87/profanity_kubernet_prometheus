import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pytest

from src.train import SimpleModel

def test_model_train():
    model = SimpleModel()
    X= ["This is a good product", "This is a shit product"]
    y = [1, 0]
    model.train_model(X, y)
    
    # Check if the model has been fitted
    assert hasattr(model.model.named_steps['classifier'], "coef_")