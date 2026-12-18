import ast
import json
import uuid
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from urllib.request import Request, urlopen

LABELS = ["cancel", "price", "other"]

SERVERS = {
    "baseline": "http://127.0.0.1:8001/api/phrase",
    "slm": "http://127.0.0.1:8000/api/phrase",
}

DATASETS = {
    "original_12": "test_intents.py",
    "extended_60": "test_intents_extended.py",
    "holdout_30": "test_intents_holdout.py",
}


def load_dataset(filename):
    tree = ast.parse(Path(filename).read_text())

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id in ("tests", "dataset"):
                        data = ast.literal_eval(node.value)

                        if isinstance(data, dict):
                            data = [
                                (text, label)
                                for label, texts in data.items()
                                for text in texts
                            ]

                        if not all(
                            isinstance(row, (tuple, list))
                            and len(row) == 2
                            and isinstance(row[0], str)
                            and row[1] in LABELS
                            for row in data
                        ):
                            raise ValueError(
                                f"Unexpected dataset format: {filename}"
                            )

                        expected_size = {
                            "test_intents.py": 12,
                            "test_intents_extended.py": 60,
                            "test_intents_holdout.py": 30,
                        }[filename]

                        if len(data) != expected_size:
                            raise ValueError(
                                f"{filename}: expected {expected_size}, "
                                f"got {len(data)}"
                            )

                        return data

    raise RuntimeError(f"Dataset not found: {filename}")


def predict(url, text):
    payload = {
        "call_id": f"ab-{uuid.uuid4().hex}",
        "speaker": "client",
        "text": text,
        "start": 0,
        "end": 3,
        "pad": None,
        "confidence": 0.0,
    }

    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = perf_counter()

    with urlopen(request, timeout=60) as response:
        result = json.load(response)

    elapsed = (perf_counter() - start) * 1000

    rules = {
        hint["rule_id"] for hint in result["hints"]
    }

    intents = set()

    if "ER-CANCEL" in rules:
        intents.add("cancel")

    if "ER-PRICE" in rules:
        intents.add("price")

    if not intents:
        intents.add("other")

    return {
        "intents": sorted(intents),
        "rules": sorted(rules),
        "latency_ms": elapsed,
        "reported_intent": result.get("intent"),
    }


def metrics(rows, server):
    times = []
    correct = 0
    f1_scores = []
    ambiguous = 0

    for row in rows:
        result = row[server]
        predicted = set(result["intents"])

        correct += predicted == {row["expected"]}
        ambiguous += len(predicted) > 1
        times.append(result["latency_ms"])

    print(f"\n--- {server.upper()} ---")
    print(f"Accuracy: {correct}/{len(rows)} "
          f"({correct / len(rows):.2%})")

    for label in LABELS:
        tp = sum(
            r["expected"] == label
            and label in r[server]["intents"]
            for r in rows
        )

        fp = sum(
            r["expected"] != label
            and label in r[server]["intents"]
            for r in rows
        )

        fn = sum(
            r["expected"] == label
            and label not in r[server]["intents"]
            for r in rows
        )

        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * p * r / (p + r) if p + r else 0

        f1_scores.append(f1)

        print(
            f"{label}: "
            f"Precision={p:.2%}, "
            f"Recall={r:.2%}, "
            f"F1={f1:.2%}"
        )

    print(f"Macro F1: {mean(f1_scores):.2%}")
    print(f"Ambiguous predictions: {ambiguous}")
    print(f"Mean latency: {mean(times):.2f} ms")
    print(f"Median latency: {median(times):.2f} ms")
    print(f"Min latency: {min(times):.2f} ms")
    print(f"Max latency: {max(times):.2f} ms")


# Прогрев обоих серверов.
for url in SERVERS.values():
    for text in (
        "Добрый день",
        "Я хочу отменить подписку",
        "Это слишком дорого",
    ):
        predict(url, text)

all_results = {}

for name, filename in DATASETS.items():
    dataset = load_dataset(filename)
    rows = []

    print(f"\n{'=' * 50}")
    print(f"DATASET: {name} ({len(dataset)} samples)")
    print("=" * 50)

    for i, (text, expected) in enumerate(dataset):
        row = {
            "text": text,
            "expected": expected,
        }

        # Чередуем порядок запросов.
        order = list(SERVERS)

        if i % 2:
            order.reverse()

        for server in order:
            row[server] = predict(SERVERS[server], text)

        rows.append(row)

    for server in SERVERS:
        metrics(rows, server)

    wins = losses = both_ok = both_wrong = 0

    print("\n--- PAIRED COMPARISON ---")

    for row in rows:
        expected = {row["expected"]}

        a = set(row["baseline"]["intents"]) == expected
        b = set(row["slm"]["intents"]) == expected

        if b and not a:
            wins += 1
            print(f"SLM WIN  | {row['text']}")

        elif a and not b:
            losses += 1
            print(f"SLM LOSS | {row['text']}")

        elif a and b:
            both_ok += 1

        else:
            both_wrong += 1

    print(f"\nSLM better: {wins}")
    print(f"Baseline better: {losses}")
    print(f"Both correct: {both_ok}")
    print(f"Both wrong: {both_wrong}")

    all_results[name] = rows

Path("baseline_results.json").write_text(
    json.dumps(all_results, ensure_ascii=False, indent=2)
)

print("\nDetailed results saved to baseline_results.json")
