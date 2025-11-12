


python -m env venv-kb
.\venv-kb\Scripts\activate

pip install -r requirements.txt


===================================

How to run tests

From your project root:

pytest tests/ -v


-v gives verbose output.

pytest will automatically detect files starting with test_ and functions starting with test_.

These tests cover:

Unit tests: initialization, training, predictions

Integration test: full pipeline from training → saving → loading → predicting

====================================