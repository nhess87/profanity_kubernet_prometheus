import os
import logging
import numpy as np
import pandas as pd
from train import SimpleModel

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_data(filepath="data/sample_data.csv"):
    """Load training data from a CSV file."""
    base_dir = os.path.dirname(__file__)  # path to current file
    full_path = os.path.join(base_dir, filepath)
    logger.info(f"Loading training data from {full_path}")

    if not os.path.exists(full_path):
        logger.error(f"File not found: {full_path}")
        raise FileNotFoundError(f"The specified file does not exist: {full_path}")

    df = pd.read_csv(full_path)

    # Validate required columns
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns.")

    logger.info(f"Loaded {len(df)} rows of training data.")
    return df

def main():
    """Main training function."""
    logger.info("Initializing training process...")

    # Initialize model
    model = SimpleModel()

    # Load and prepare data
    df = load_data()
    X, y = df["text"], df["label"]
    logger.info(f"Prepared training data with {len(X)} samples.")

    # Train model
    logger.info("Training the model...")
    model.train_model(X, y)
    logger.info("Model training completed successfully.")

    # Save model
    model.save_model("models/model.joblib")
    logger.info("Model saved to models/model.joblib")

if __name__ == "__main__":
    main()