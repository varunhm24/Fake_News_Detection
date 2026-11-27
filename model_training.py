import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "cleaned_news_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
CHART_DIR = BASE_DIR / "charts"

MODEL_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("       FAKE NEWS DETECTION - MODEL TRAINING")
print("=" * 60)

print("\nLoading dataset...")
data = pd.read_csv(DATASET_PATH)

X_text = data["cleaned_content"].fillna("")
y = data["label"]

print("Dataset records:", len(data))

print("\nLoading saved TF-IDF vectorizer...")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

print("Transforming text...")
X = vectorizer.transform(X_text)

print("Feature matrix:", X.shape)

print("\nSplitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        C=5,
        solver="liblinear"
    ),
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Linear SVM": LinearSVC(C=1.0, max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=30,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    )
}

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "-" * 55)
    print("Training:", name)

    try:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        trained_models[name] = model

        print("Accuracy :", round(accuracy * 100, 2), "%")
        print("Precision:", round(precision * 100, 2), "%")
        print("Recall   :", round(recall * 100, 2), "%")
        print("F1 Score :", round(f1 * 100, 2), "%")

        if name == "Logistic Regression":
            joblib.dump(
                classification_report(
                    y_test,
                    predictions,
                    target_names=["Fake", "Real"],
                    output_dict=True,
                    zero_division=0
                ),
                CHART_DIR / "classification_report.pkl"
            )

    except Exception as error:
        print("Training failed:", error)

if not results:
    raise RuntimeError("All model training attempts failed.")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n" + "=" * 60)
print("             MODEL COMPARISON RESULTS")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv(
    CHART_DIR / "model_comparison.csv",
    index=False
)

best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

print("\nBest model:", best_name)

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl",
    compress=3
)

print("Best model saved successfully!")

best_predictions = best_model.predict(X_test)

report = classification_report(
    y_test,
    best_predictions,
    target_names=["Fake", "Real"],
    output_dict=True,
    zero_division=0
)

with open(CHART_DIR / "classification_report.json", "w") as file:
    json.dump(report, file, indent=4)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fake", "Real"],
    yticklabels=["Fake", "Real"]
)
plt.title("Confusion Matrix - " + best_name)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(CHART_DIR / "confusion_matrix.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 6))
plot_data = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
]
plot_data.plot(kind="bar", figsize=(10, 6))
plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(CHART_DIR / "model_comparison.png", dpi=150)
plt.close()

print("\nTraining completed successfully!")
print("Results saved in:", CHART_DIR)
print("Best model:", best_name)
