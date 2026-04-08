import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def error_analysis(model_path, test_path):
    # Load model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Load data
    df = pd.read_csv(test_path)
    X = df.drop("target", axis=1)
    y = df["target"]

    # Predict
    y_pred = model.predict(X)

    # Confusion matrix
    cm = confusion_matrix(y, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()

    plt.savefig("confusion_matrix.png")

if __name__ == "__main__":
    error_analysis(
        "model.pkl",
        "data/processed/test.csv"
    )