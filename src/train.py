import pandas as pd
import yaml
import mlflow
import mlflow.sklearn
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def main():
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_csv("data/processed/final.csv")
    X = df.drop("stroke", axis=1)
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"],
        stratify=y
    )

    mlflow.start_run()

    model = LogisticRegression(max_iter=config["training"]["max_iter"])
    model.fit(X_train, y_train)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("max_iter", config["training"]["max_iter"])

    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    mlflow.sklearn.log_model(model, "stroke_model")

    mlflow.end_run()

if __name__ == "__main__":
    main()
