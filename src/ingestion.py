import pandas as pd
import yaml
import os

def main():
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    df = pd.read_excel(config["data"]["raw_path"])

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/ingested.csv", index=False)

if __name__ == "__main__":
    main()
