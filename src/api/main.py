from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, generate_latest
from fastapi.responses import PlainTextResponse
from typing import List, Union
from src.train import SimpleModel
import logging

# -------------------------------------------------
# Logging Configuration
# -------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------------------------
# Metrics
# -------------------------------------------------
model_predictions_counter = Counter(
    "model_predictions_total",
    "Total number of predictions served by the model"
)
model_training_counter = Counter(
    "model_training_total",
    "Total number of times the model has been trained"
)

# -------------------------------------------------
# FastAPI App
# -------------------------------------------------
app = FastAPI(title="Profanity Model API")

# -------------------------------------------------
# Model Loading
# -------------------------------------------------
try:
    model = SimpleModel.load_model("src/models/model.joblib")
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None


# -------------------------------------------------
# Schemas
# -------------------------------------------------
class PredictionRequest(BaseModel):
    text: Union[str, List[str]]

class TrainingRequest(BaseModel):
    texts: List[str]
    labels: List[int]


# -------------------------------------------------
# Routes
# -------------------------------------------------
@app.post("/predict")
def predict(data: PredictionRequest):
    try:
        if model is None:
            raise HTTPException(status_code=500, detail="Model not loaded.")
        model_predictions_counter.inc()

        if isinstance(data.text, str):
            preds = model.predict([data.text])
        else:
            preds = model.predict(data.text)
        return {"predictions": preds.tolist()}
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
def train(data: TrainingRequest):
    try:
        if len(data.texts) != len(data.labels):
            raise HTTPException(status_code=400, detail="Length mismatch between texts and labels")

        from train import SimpleModel
        new_model = SimpleModel()
        new_model.train_model(data.texts, data.labels)
        new_model.save_model()

        model_training_counter.inc()
        return {"message": "Model retrained successfully."}
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return generate_latest()
