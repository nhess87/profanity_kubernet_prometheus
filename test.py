from src.train import SimpleModel


pipeline = SimpleModel.load_model("src/models/model.joblib")

print(pipeline.predict(["completely clean example fucking good"]))