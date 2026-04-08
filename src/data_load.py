import pandas as pd
from sklearn.datasets import load_breast_cancer
import os

def load_and_save_data(output_path):
    data = load_breast_cancer()

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    load_and_save_data("data/raw/data.csv")