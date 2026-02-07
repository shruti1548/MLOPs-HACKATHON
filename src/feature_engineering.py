import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    df = pd.read_csv("data/processed/processed.csv")

    X = df.drop("stroke", axis=1)
    y = df["stroke"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    final_df = pd.DataFrame(X_scaled, columns=X.columns)
    final_df["stroke"] = y.values

    final_df.to_csv("data/processed/final.csv", index=False)

if __name__ == "__main__":
    main()
