
import csv
import re
import numpy as np

from listen import listen_for_command, _model
import vad_record


TESTS = [
    ("short", "Hello"),
    ("medium", "What is the capital of Qatar"),
    ("long", "Can you explain the difference between supervised and unsupervised machine learning and give me an example of each"),
    ("silence", "")
]

REPETITIONS = 2
OUTPUT_FILE = "vad_results.csv"


def normalize(text):
    return re.findall(r"\b\w+\b", text.lower())


def word_error_rate(reference, prediction):
    ref = normalize(reference)
    pred = normalize(prediction)

    if not ref:
        return None

    dp = list(range(len(pred) + 1))

    for i, ref_word in enumerate(ref, 1):
        row = [i]

        for j, pred_word in enumerate(pred, 1):
            cost = int(ref_word != pred_word)

            row.append(min(
                dp[j] + 1,
                row[j - 1] + 1,
                dp[j - 1] + cost
            ))

        dp = row

    return dp[-1] / len(ref)


def main():
    results = []

    print("\nWarming up Whisper...")
    _model.transcribe(
        np.zeros(16000, dtype=np.float32),
        fp16=False,
        language="en"
    )

    fields = [
        "test",
        "trial",
        "method",
        "reference",
        "transcription",
        "recording_time",
        "transcription_time",
        "total_time",
        "audio_duration",
        "whisper_called",
        "wer"
    ]

    with open(OUTPUT_FILE, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for trial in range(REPETITIONS):
            for i, (test_name, reference) in enumerate(TESTS):

                methods = ["fixed", "vad"]

                if (i + trial) % 2:
                    methods.reverse()

                for method in methods:
                    print("\n" + "=" * 60)
                    print(f"Trial: {len(results) + 1}/16")
                    print(f"Repetition: {trial + 1}")
                    print(f"Test: {test_name}")
                    print(f"Method: {method}")

                    if reference:
                        print(f"Say: {reference}")
                    else:
                        print("Remain completely silent.")

                    input("Press Enter when ready...")

                    metrics = {}

                    transcription = listen_for_command(
                        duration=5,
                        use_vad=(method == "vad"),
                        metrics=metrics
                    )

                    wer = word_error_rate(
                        reference, transcription
                    )

                    result = {
                        "test": test_name,
                        "trial": trial + 1,
                        "method": method,
                        "reference": reference,
                        "transcription": transcription,
                        **metrics,
                        "wer": wer
                    }

                    results.append(result)
                    writer.writerow(result)
                    f.flush()

                    print(f"Recording: {metrics['recording_time']:.3f}s")
                    print(f"Whisper: {metrics['transcription_time']:.3f}s")
                    print(f"Total: {metrics['total_time']:.3f}s")

                    if wer is not None:
                        print(f"WER: {wer * 100:.2f}%")
                    else:
                        print(f"Whisper called: {metrics['whisper_called']}")

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")

    for test_name, _ in TESTS:
        print(f"\n{test_name.upper()}")

        for method in ["fixed", "vad"]:
            rows = [
                r for r in results
                if r["test"] == test_name
                and r["method"] == method
            ]

            recording = np.mean([
                r["recording_time"] for r in rows
            ])

            total = np.mean([
                r["total_time"] for r in rows
            ])

            print(
                f"{method}: recording={recording:.3f}s, "
                f"total={total:.3f}s"
            )

            if test_name != "silence":
                wer = np.mean([r["wer"] for r in rows])
                print(f"Average WER: {wer * 100:.2f}%")
            else:
                calls = sum(r["whisper_called"] for r in rows)
                print(f"Whisper calls: {calls}/{len(rows)}")
                false_outputs = sum(
                    bool(r["transcription"].strip())
                    for r in rows
                )
                print(f"Nonempty outputs: {false_outputs}/{len(rows)}")

    print(f"\nResults saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
