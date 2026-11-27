
import re
import pandas as pd
import nltk

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Project paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset" / "news_dataset.csv"
OUTPUT_FILE = BASE_DIR / "dataset" / "cleaned_news_dataset.csv"

# NLTK setup
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()


def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove URLs, HTML tags and emails
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # Keep only English letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize and clean
    words = text.split()

    cleaned_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(cleaned_words)


def preprocess_dataset():

    print("=" * 55)
    print("       OPTIMIZED NLP PREPROCESSING")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    # Load only required columns
    data = pd.read_csv(
        INPUT_FILE,
        usecols=["content", "label"]
    )

    print("\nOriginal shape:", data.shape)

    # Process articles
    cleaned_content = []

    for index, text in enumerate(data["content"]):

        cleaned_content.append(clean_text(text))

        if (index + 1) % 5000 == 0:
            print(f"Processed {index + 1} articles")

    # Create a smaller output dataset
    result = pd.DataFrame({
        "content": data["content"],
        "cleaned_content": cleaned_content,
        "label": data["label"]
    })

    # Remove empty cleaned articles
    result = result[
        result["cleaned_content"].str.len() > 0
    ].copy()

    print("\nSaving optimized dataset...")

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print("\nPreprocessing completed successfully!")
    print("Final records:", len(result))
    print("Output:", OUTPUT_FILE)
    print("Output size:", round(OUTPUT_FILE.stat().st_size / (1024 * 1024), 2), "MB")

    print("\nLabel distribution:")
    print(result["label"].value_counts().sort_index())


if __name__ == "__main__":
    preprocess_dataset()
