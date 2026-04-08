import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split

def load_params(params_path):
    with open(params_path, "r") as file:
        params = yaml.safe_load(file)
    return params

def preprocess(input_path, train_path, test_path, params_path):
    # Load params
    params = load_params(params_path)
    test_size = params["data"]["test_size"]
    random_state = params["data"]["random_state"]

    # Load dataset
    df = pd.read_csv(input_path)

    # Split data
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state
    )

    # Create directories
    os.makedirs(os.path.dirname(train_path), exist_ok=True)

    # Save files
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

if __name__ == "__main__":
    preprocess(
        "data/raw/data.csv",
        "data/processed/train.csv",
        "data/processed/test.csv",
        "params.yaml"
    )