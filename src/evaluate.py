import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    df = pd.read_csv("data/processed/final.csv")
    X = df.drop("stroke", axis=1)
    y = df["stroke"]

    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    preds = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds),
        "recall": recall_score(y, preds),
        "f1_score": f1_score(y, preds)
    }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    main()
