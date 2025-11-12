import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import os


import logging

logging.basicConfig(level= logging.INFO)
logger = logging.getLogger(__name__)



class SimpleModel:
    
    def __init__(self):
        """ Initialize the profanity detection pipeline"""
        vectorizer = CountVectorizer(
            analyzer='char_wb',      # character n-grams within word boundaries
            ngram_range=(3, 5),      # captures parts of words
            strip_accents='unicode'
        )

        classifier = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            class_weight='balanced'   # helps with imbalanced datasets
        )

        self.model = Pipeline([
            ('vectorizer', vectorizer),
            ('classifier', classifier)
        ])
        logger.info("Initialized SimpleModel with TfidfVectorizer and LogisticRegression.")
        
    def train_model (self, X,y):
        """ Train the model with input data X and labels y """
        logger.info("Starting model training...")
        self.model.fit(X,y)
        logger.info("Model training completed.")
        
    def predict(self, X):
        return self.model.predict(X)

    def save_model(self, filepath = "/models/model.joblib"):
        """ Save the trained model to the specified filepath on disk """
        abs_path = os.path.abspath(filepath)
        directory = os.path.dirname(abs_path)
        # Create the directory if it doesn't exist
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")
        # Save the model
        logger.info(f"Saving model to {abs_path}")
        joblib.dump(self.model, abs_path)
        logger.info(f"Model saved to {abs_path}")


    @staticmethod
    def load_model(filepath= "/src/models/model.joblib"):
        """ Load a trained model from the specified filepath on disk """
        logger.info(f"Loading model from {filepath}")
        return joblib.load(filepath)
        