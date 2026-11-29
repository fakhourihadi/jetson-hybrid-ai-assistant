
import time
import csv
import statistics

import main as baseline
import main_hybrid as hybrid

questions = [
    "What object am I holding?",
    "What is the capital of Lebanon?",
    "What color is my shirt?",
    "Explain machine learning."
]

results = []

baseline.warmup()

for trial in range(2):

    for i, question in enumerate(questions):

        print("\nQUESTION:", question)
        input("Press Enter when ready...")

        systems = [
            ("Baseline", baseline),
            ("Hybrid", hybrid)
        ]

        if (i + trial) % 2 == 1:
            systems.reverse()

        for name, system in systems:

            print(f"\nTesting {name}")

            start = time.perf_counter()
            system.handle_command(question)
            elapsed = time.perf_counter() - start

            results.append({
                "trial": trial + 1,
                "question": question,
                "system": name,
                "latency": elapsed
            })

            print(f"[TOTAL TIME] {elapsed:.4f}s")

with open("intent_classifier/system_results.csv",
          "w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 50)
print("SYSTEM BENCHMARK RESULTS")
print("=" * 50)

baseline_times = [
    r["latency"] for r in results
    if r["system"] == "Baseline"
]

hybrid_times = [
    r["latency"] for r in results
    if r["system"] == "Hybrid"
]

b = statistics.mean(baseline_times)
h = statistics.mean(hybrid_times)

print(f"Baseline mean: {b:.4f}s")
print(f"Hybrid mean: {h:.4f}s")
print(f"Speedup: {b / h:.2f}x")
print(f"Latency reduction: {(1 - h / b) * 100:.2f}%")

print("Results saved.")
