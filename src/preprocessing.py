import pandas as pd
import yaml

def main():
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_csv("data/processed/ingested.csv")

    # Drop ID column
    df = df.drop(columns=["id"])

    # Fill missing BMI values
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    # Encode categorical columns
    categorical_cols = [
        "gender", "ever_married", "work_type",
        "Residence_type", "smoking_status"
    ]

    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    df.to_csv(config["data"]["processed_path"], index=False)

if __name__ == "__main__":
    main()
