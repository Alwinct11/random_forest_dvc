import pandas as pd
import pickle

def feature_importance(model_path, train_path, output_path):
    # Load model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Load data
    df = pd.read_csv(train_path)
    X = df.drop("target", axis=1)

    # Get importance
    importance = model.feature_importances_

    # Create dataframe
    feat_df = pd.DataFrame({
        "feature": X.columns,
        "importance": importance
    })

    # Sort and get top 10
    feat_df = feat_df.sort_values(by="importance", ascending=False).head(10)

    # Save
    feat_df.to_csv(output_path, index=False)

if __name__ == "__main__":
    feature_importance(
        "model.pkl",
        "data/processed/train.csv",
        "feature_importance.csv"
    )