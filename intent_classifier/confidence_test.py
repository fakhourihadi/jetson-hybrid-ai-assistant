
import csv
from pathlib import Path
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "dataset.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

X = [row["question"] for row in rows]
y = np.array([int(row["label"]) for row in rows])
groups = [row["group"] for row in rows]

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Naive Bayes": MultinomialNB()
}

cv = StratifiedGroupKFold(
    n_splits=4, shuffle=True, random_state=42
)

thresholds = [
    (0.10, 0.60),
    (0.20, 0.60),
    (0.25, 0.60),
    (0.30, 0.60),
    (0.20, 0.65),
    (0.25, 0.65),
    (0.30, 0.65)
]

for name, model in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", model)
    ])

    probabilities = cross_val_predict(
        pipeline, X, y,
        groups=groups,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    for low, high in thresholds:

        predictions = np.full(len(y), -1)

        predictions[probabilities <= low] = 0
        predictions[probabilities >= high] = 1

        accepted = predictions != -1
        fallback = predictions == -1

        coverage = accepted.mean()

        if accepted.sum() > 0:
            accuracy = (
                predictions[accepted] == y[accepted]
            ).mean()
        else:
            accuracy = None

        false_negatives = np.sum(
            (predictions == 0) & (y == 1)
        )

        false_positives = np.sum(
            (predictions == 1) & (y == 0)
        )

        print(f"\nThresholds: {low} / {high}")
        print(f"Direct classifications: {accepted.sum()}")
        print(f"Gemma fallbacks: {fallback.sum()}")
        print(f"Coverage: {coverage:.2%}")

        if accuracy is not None:
            print(f"Direct accuracy: {accuracy:.2%}")
        else:
            print("Direct accuracy: N/A")

        print(f"False negatives: {false_negatives}")
        print(f"False positives: {false_positives}")
