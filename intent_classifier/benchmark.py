
import csv
import time
import joblib
import requests
import numpy as np

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "gemma3:4b"

LOW_THRESHOLD = 0.10
HIGH_THRESHOLD = 0.60


def load_dataset(filename):
    with open(BASE_DIR / filename, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    X = [row["question"] for row in rows]
    y = [int(row["label"]) for row in rows]

    return X, y


def gemma_classifier(question):
    # Same classification prompt as the original assistant.
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": (
                "Does this question require looking at a camera image to answer? "
                "Answer only YES or NO.\n"
                f"Question: '{question}'"
            ),
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    answer = response.json().get(
        "response", ""
    ).strip().upper()

    if answer not in ("YES", "NO"):
        print("Warning: unexpected Gemma answer:", answer)

    return int("YES" in answer)


def hybrid_classifier(question):
    probability = float(
        classifier.predict_proba([question])[0][1]
    )

    if probability <= LOW_THRESHOLD:
        return 0, probability, False

    if probability >= HIGH_THRESHOLD:
        return 1, probability, False

    prediction = gemma_classifier(question)

    return prediction, probability, True


def report(name, actual, predicted, durations):
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(f"Accuracy:  {accuracy_score(actual, predicted):.2%}")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0):.2%}")
    print(f"Recall:    {recall_score(actual, predicted, zero_division=0):.2%}")
    print(f"F1 Score:  {f1_score(actual, predicted, zero_division=0):.2%}")

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

    print(f"Mean latency:   {np.mean(durations):.4f} seconds")
    print(f"Median latency: {np.median(durations):.4f} seconds")
    print(f"Total time:     {sum(durations):.4f} seconds")


# Load separate training and testing datasets.
X_train, y_train = load_dataset("dataset.csv")
X_test, y_test = load_dataset("test_dataset.csv")

assert len(X_train) == 96
assert len(X_test) == 32

assert not set(
    q.strip().lower() for q in X_train
).intersection(
    q.strip().lower() for q in X_test
)

# Train the selected classifier.
classifier = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB())
])

classifier.fit(X_train, y_train)

joblib.dump(classifier, BASE_DIR / "classifier.joblib")

print("Training completed.")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Warm up Gemma before measuring inference.
print("\nWarming up Gemma 3...")
gemma_classifier("What is mathematics?")
print("Gemma ready.")

baseline_predictions = []
hybrid_predictions = []

baseline_times = []
hybrid_times = []

fallback_count = 0
results = []

for i, (question, actual) in enumerate(zip(X_test, y_test)):

    # Alternate execution order to reduce ordering bias.
    if i % 2 == 0:
        start = time.perf_counter()
        baseline = gemma_classifier(question)
        baseline_time = time.perf_counter() - start

        start = time.perf_counter()
        hybrid, probability, fallback = hybrid_classifier(question)
        hybrid_time = time.perf_counter() - start

    else:
        start = time.perf_counter()
        hybrid, probability, fallback = hybrid_classifier(question)
        hybrid_time = time.perf_counter() - start

        start = time.perf_counter()
        baseline = gemma_classifier(question)
        baseline_time = time.perf_counter() - start

    baseline_predictions.append(baseline)
    hybrid_predictions.append(hybrid)

    baseline_times.append(baseline_time)
    hybrid_times.append(hybrid_time)

    fallback_count += int(fallback)

    results.append({
        "question": question,
        "actual": actual,
        "gemma_prediction": baseline,
        "hybrid_prediction": hybrid,
        "vision_probability": probability,
        "gemma_fallback": fallback,
        "gemma_latency": baseline_time,
        "hybrid_latency": hybrid_time
    })

    print(f"\n[{i + 1}/{len(X_test)}] {question}")
    print(f"Actual: {actual}")
    print(f"Gemma:  {baseline} | {baseline_time:.4f}s")
    print(f"Hybrid: {hybrid} | {hybrid_time:.4f}s")
    print(f"Vision probability: {probability:.4f}")
    print(f"Gemma fallback: {fallback}")


report(
    "ORIGINAL GEMMA CLASSIFIER",
    y_test, baseline_predictions, baseline_times
)

report(
    "OUR HYBRID CLASSIFIER",
    y_test, hybrid_predictions, hybrid_times
)

coverage = 1 - fallback_count / len(X_test)

speedup = np.mean(baseline_times) / np.mean(hybrid_times)

reduction = (
    1 - np.mean(hybrid_times) / np.mean(baseline_times)
) * 100

print("\n" + "=" * 50)
print("OPTIMIZATION RESULTS")
print("=" * 50)

print(f"Gemma fallbacks: {fallback_count}/{len(X_test)}")
print(f"Gemma calls avoided: {coverage:.2%}")
print(f"Classification speedup: {speedup:.2f}x")
print(f"Classification latency reduction: {reduction:.2f}%")

with open(
    BASE_DIR / "benchmark_results.csv",
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to benchmark_results.csv")
