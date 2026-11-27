import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "cleaned_news_dataset.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("TF-IDF FEATURE EXTRACTION")
print("=" * 55)

print("\nLoading dataset...")
data = pd.read_csv(DATASET_PATH)

X_text = data["cleaned_content"].fillna("")

print("Dataset shape:", data.shape)

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    dtype="float32"
)

print("\nConverting text into TF-IDF features...")
X = vectorizer.fit_transform(X_text)

print("\nTF-IDF extraction completed!")
print("Feature matrix shape:", X.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

print("\nSaving vectorizer...")
joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.pkl",
    compress=3
)

print("Vectorizer saved successfully!")
print("Feature extraction completed successfully!")
