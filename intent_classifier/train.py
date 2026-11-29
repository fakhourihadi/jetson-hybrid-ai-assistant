
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "dataset.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

X = [row["question"] for row in rows]
y = [int(row["label"]) for row in rows]
groups = [row["group"] for row in rows]

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    )
}

cv = StratifiedGroupKFold(
    n_splits=4, shuffle=True, random_state=42
)

for name, model in models.items():

    
    pipeline = Pipeline([
        ("features", FeatureUnion([
            ("word_tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b\w+\b"
            )),
            ("char_tfidf", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5)
            ))
        ])),
        ("classifier", model)
    ])


    predictions = cross_val_predict(
        pipeline, X, y, groups=groups, cv=cv
    )

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    print(f"Accuracy:  {accuracy_score(y, predictions):.4f}")
    print(f"Precision: {precision_score(y, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y, predictions, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y, predictions, zero_division=0):.4f}")

    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))


    print("\nFalse Negatives (missed camera requests):")
    for question, actual, predicted in zip(X, y, predictions):
        if actual == 1 and predicted == 0:
            print("-", question)

    print("\nFalse Positives (unnecessary camera requests):")
    for question, actual, predicted in zip(X, y, predictions):
        if actual == 0 and predicted == 1:
            print("-", question)

