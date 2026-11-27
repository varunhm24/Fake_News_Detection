import re
import joblib
import nltk
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    cleaned_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(cleaned_words)


print("=" * 55)
print("       FAKE NEWS DETECTION - PREDICTION TEST")
print("=" * 55)

model = joblib.load(MODEL_DIR / "best_model.pkl")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

print("\nModel and vectorizer loaded successfully!")

while True:
    news = input("\nEnter news article (or type 'exit'): ").strip()

    if news.lower() == "exit":
        print("Prediction testing completed.")
        break

    if not news:
        print("Please enter some news text.")
        continue

    cleaned_news = clean_text(news)

    if not cleaned_news:
        print("Please enter meaningful news text.")
        continue

    transformed_text = vectorizer.transform([cleaned_news])
    prediction = model.predict(transformed_text)[0]

    print("\n" + "-" * 40)

    if prediction == 0:
        print("RESULT: FAKE NEWS")
    else:
        print("RESULT: REAL NEWS")

    print("-" * 40)
