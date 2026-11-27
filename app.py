import re
import sqlite3
import joblib
import nltk
import pandas as pd

from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CHART_DIR = BASE_DIR / "charts"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_FILE = DATABASE_DIR / "predictions.db"

app = Flask(__name__)
app.secret_key = "fake-news-detection-local-secret-key"

DATABASE_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# LOAD NLP RESOURCES
# --------------------------------------------------

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()


def clean_text(text):
    if not text:
        return ""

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


# --------------------------------------------------
# LOAD TRAINED MODEL AND VECTORIZER
# --------------------------------------------------

model_path = MODEL_DIR / "best_model.pkl"
vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"

if not model_path.exists() or not vectorizer_path.exists():
    raise FileNotFoundError(
        "Trained model or TF-IDF vectorizer is missing from the models folder."
    )

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

print("Trained Linear SVM model loaded successfully.")
print("TF-IDF vectorizer loaded successfully.")


# --------------------------------------------------
# DATABASE FUNCTIONS
# --------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                news_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


initialize_database()


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    submitted_news = ""

    if request.method == "POST":

        submitted_news = request.form.get("news", "").strip()

        if not submitted_news:
            flash("Please enter a news article before checking.")
            return render_template("index.html", result=None)

        cleaned_news = clean_text(submitted_news)

        if not cleaned_news:
            flash("Please enter meaningful English news text.")
            return render_template("index.html", result=None)

        try:
            transformed_news = vectorizer.transform([cleaned_news])
            prediction = int(model.predict(transformed_news)[0])

            if prediction == 0:
                result = "FAKE"
            else:
                result = "REAL"

            with get_connection() as connection:
                connection.execute("""
                    INSERT INTO predictions
                    (news_text, prediction, created_at)
                    VALUES (?, ?, ?)
                """, (
                    submitted_news,
                    result,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ))

        except Exception as error:
            app.logger.exception("Prediction failed")
            flash("Unable to process this article. Please try again.")

    return render_template(
        "index.html",
        result=result,
        submitted_news=submitted_news
    )


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

@app.route("/dashboard")
def dashboard():

    with get_connection() as connection:
        history = connection.execute("""
            SELECT * FROM predictions
            ORDER BY id DESC
            LIMIT 20
        """).fetchall()

        total = connection.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        fake_count = connection.execute("""
            SELECT COUNT(*) FROM predictions
            WHERE prediction = 'FAKE'
        """).fetchone()[0]

        real_count = connection.execute("""
            SELECT COUNT(*) FROM predictions
            WHERE prediction = 'REAL'
        """).fetchone()[0]

    comparison_file = CHART_DIR / "model_comparison.csv"

    if comparison_file.exists():
        comparison = pd.read_csv(comparison_file)
        model_results = comparison.to_dict(orient="records")
    else:
        model_results = []

    return render_template(
        "dashboard.html",
        history=history,
        total=total,
        fake_count=fake_count,
        real_count=real_count,
        model_results=model_results
    )


# --------------------------------------------------
# DISPLAY TRAINING CHARTS
# --------------------------------------------------

@app.route("/charts/<path:filename>")
def chart_file(filename):
    return send_from_directory(CHART_DIR, filename)


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("FAKE NEWS DETECTION SYSTEM")
    print("=" * 50)
    print("Open this address in your browser:")
    print("http://127.0.0.1:5000")
    print("=" * 50)

    app.run(debug=True, host="127.0.0.1", port=5000)
