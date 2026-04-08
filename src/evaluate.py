import pandas as pd
import json
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def evaluate(model_path, test_path, metrics_path):
    # Load model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Load data
    df = pd.read_csv(test_path)

    X = df.drop("target", axis=1)
    y = df["target"]

    # Predictions
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    # Metrics
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1_score": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_prob)
    }

    # Save metrics
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    evaluate(
        "model.pkl",
        "data/processed/test.csv",
        "metrics.json"
    )