import pandas as pd
import yaml
import pickle
from sklearn.ensemble import RandomForestClassifier

def load_params(params_path):
    with open(params_path, "r") as file:
        params = yaml.safe_load(file)
    return params

def train_model(train_path, model_path, params_path):
    # Load params
    params = load_params(params_path)
    train_params = params["train"]

    # Load data
    df = pd.read_csv(train_path)

    X = df.drop("target", axis=1)
    y = df["target"]

    # Initialize model
    model = RandomForestClassifier(
        n_estimators=train_params["n_estimators"],
        max_depth=train_params["max_depth"],
        min_samples_split=train_params["min_samples_split"],
        random_state=train_params["random_state"]
    )

    # Train
    model.fit(X, y)

    # Save model
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

if __name__ == "__main__":
    train_model(
        "data/processed/train.csv",
        "model.pkl",
        "params.yaml"
    )