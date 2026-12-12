import pandas as pd

for game in ["clair_obscur", "overwatch", "spacebase_df9"]:
    df = pd.read_csv(f"data/cleaned/{game}.csv", encoding="utf-8-sig")
    sample = df.groupby("recommended", group_keys=False).sample(frac=50 / len(df), random_state=42)
    sample.to_csv(f"Evaluation/reference/{game}_ref_sample.csv", index=False)