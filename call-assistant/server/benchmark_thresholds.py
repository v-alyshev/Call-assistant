import ast
import json
import torch
from itertools import product
from pathlib import Path
from collections import Counter
from intent_classifier import IntentClassifier

torch.set_num_threads(6)
torch.set_num_interop_threads(1)

# Извлекаем существующий набор без запуска теста.
tree = ast.parse(
    Path("test_intents_extended.py").read_text()
)

dataset = next(
    ast.literal_eval(node.value)
    for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "dataset"
        for t in node.targets
    )
)

classifier = IntentClassifier()
records = []

for expected, texts in dataset.items():
    for text in texts:
        records.append({
            "text": text,
            "expected": expected,
            "scores": classifier.classify_scores(text),
        })

Path("intent_scores.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2)
)

labels = ["cancel", "price", "other"]


def predict(scores, tc, tp):
    candidates = {}

    if scores["cancel"] >= tc:
        candidates["cancel"] = scores["cancel"]

    if scores["price"] >= tp:
        candidates["price"] = scores["price"]

    return (
        max(candidates, key=candidates.get)
        if candidates else "other"
    )


def evaluate(tc, tp):
    matrix = Counter()

    for row in records:
        actual = predict(row["scores"], tc, tp)
        matrix[row["expected"], actual] += 1

    correct = sum(matrix[x, x] for x in labels)
    f1 = []

    for label in labels:
        tp_ = matrix[label, label]
        fp = sum(
            matrix[x, label]
            for x in labels if x != label
        )
        fn = sum(
            matrix[label, x]
            for x in labels if x != label
        )

        denom = 2 * tp_ + fp + fn
        f1.append(2 * tp_ / denom if denom else 0)

    return correct, sum(f1) / 3, matrix


results = []

thresholds = [i / 100 for i in range(5, 100, 5)]

for tc, tp in product(thresholds, repeat=2):
    correct, f1, matrix = evaluate(tc, tp)
    results.append((correct, f1, tc, tp))

results.sort(
    key=lambda x: (x[1], x[0]),
    reverse=True,
)

print("\n=== TOP 15 CONFIGURATIONS ===")

for correct, f1, tc, tp in results[:15]:
    print(
        f"cancel={tc:.2f} | price={tp:.2f} | "
        f"Accuracy={correct}/60 ({correct/60:.2%}) | "
        f"Macro F1={f1:.2%}"
    )

correct, f1, tc, tp = results[0]

print("\n=== BEST CONFIGURATION ===")
print(f"Cancel threshold: {tc:.2f}")
print(f"Price threshold: {tp:.2f}")

_, _, matrix = evaluate(tc, tp)

print("\n=== CONFUSION MATRIX ===")
print(f"{'Expected':10s}", *[f"{x:>8s}" for x in labels])

for expected in labels:
    print(
        f"{expected:10s}",
        *[f"{matrix[expected, x]:8d}" for x in labels]
    )

print("\n=== ERRORS ===")

for row in records:
    actual = predict(row["scores"], tc, tp)
    if actual != row["expected"]:
        print(
            f"{row['text']}: "
            f"{row['expected']} -> {actual}"
        )
