
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

FAKE_FILE = DATASET_DIR / "Fake.csv"
REAL_FILE = DATASET_DIR / "True.csv"
OUTPUT_FILE = DATASET_DIR / "news_dataset.csv"


def prepare_dataset():

    print("=" * 55)
    print("       FAKE NEWS DATASET PREPARATION")
    print("=" * 55)

    # Check whether dataset files exist
    if not FAKE_FILE.exists():
        raise FileNotFoundError(f"Missing file: {FAKE_FILE}")

    if not REAL_FILE.exists():
        raise FileNotFoundError(f"Missing file: {REAL_FILE}")

    # Load CSV files
    fake_df = pd.read_csv(FAKE_FILE)
    real_df = pd.read_csv(REAL_FILE)

    print("\nOriginal Dataset Information")
    print("-" * 55)
    print("Fake news records:", len(fake_df))
    print("Real news records:", len(real_df))

    # Verify required columns
    required_columns = {"title", "text"}

    for name, df in [("Fake", fake_df), ("Real", real_df)]:
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}.csv is missing columns: {missing}"
            )

    # Assign labels
    fake_df["label"] = 0
    real_df["label"] = 1

    # Combine datasets
    data = pd.concat(
        [fake_df, real_df],
        ignore_index=True
    )

    # Handle missing values
    data["title"] = data["title"].fillna("")
    data["text"] = data["text"].fillna("")

    # Remove records without news content
    data["content"] = (
        data["title"].astype(str) + " " +
        data["text"].astype(str)
    ).str.strip()

    data = data[data["content"].str.len() > 0].copy()

    # Remove duplicate news articles
    data.drop_duplicates(
        subset=["content"],
        inplace=True
    )

    # Shuffle dataset
    data = data.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # Keep useful columns
    final_columns = ["title", "text", "content", "label"]

    if "subject" in data.columns:
        final_columns.insert(2, "subject")

    data = data[final_columns]

    # Save prepared dataset
    data.to_csv(OUTPUT_FILE, index=False)

    # Display final results
    print("\nPrepared Dataset Information")
    print("-" * 55)

    print("Total records:", len(data))
    print("Fake news:", (data["label"] == 0).sum())
    print("Real news:", (data["label"] == 1).sum())

    print("\nMissing values:")
    print(data[["title", "text", "content", "label"]].isnull().sum())

    print("\nLabel distribution:")
    print(data["label"].value_counts().sort_index())

    print("\nSample records:")
    print(data[["title", "label"]].head())

    print("\nDataset saved successfully!")
    print("Location:", OUTPUT_FILE)

    print("=" * 55)


if __name__ == "__main__":
    prepare_dataset()
