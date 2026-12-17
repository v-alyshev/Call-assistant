import json
import uuid
from urllib.request import Request, urlopen
from time import perf_counter
from statistics import mean, median

URL = "http://127.0.0.1:8000/api/phrase"

ANGRY = {"P": -0.8, "A": 0.8, "D": 0.0}
SAD = {"P": -0.8, "A": -0.5, "D": 0.0}
POSITIVE = {"P": 0.8, "A": 0.0, "D": 0.0}

# text, speaker, pad, expected intent, expected rules
tests = [
    (
        "Мне больше не нужны ваши услуги",
        "client", None, "cancel",
        {"ER-CANCEL"},
    ),
    (
        "Прекратите обслуживание моего номера",
        "client", None, "cancel",
        {"ER-CANCEL"},
    ),
    (
        "Я не готов столько платить",
        "client", None, "price",
        {"ER-PRICE"},
    ),
    (
        "Я не хочу отменять подписку",
        "client", None, "other",
        set(),
    ),
    (
        "Какая цена вашего тарифа?",
        "client", None, "other",
        set(),
    ),
    (
        "Я хочу отменить подписку",
        "client", ANGRY, "cancel",
        {"ER-CANCEL", "ER-CANCEL-ANGRY", "ER-ANGRY"},
    ),
    (
        "Когда подключат интернет?",
        "client", ANGRY, "other",
        {"ER-ANGRY"},
    ),
    (
        "Когда подключат интернет?",
        "client", SAD, "other",
        {"ER-SAD"},
    ),
    (
        "Спасибо за помощь",
        "client", POSITIVE, "other",
        {"ER-POSITIVE"},
    ),
    (
        "Я хочу отменить подписку",
        "operator", ANGRY, None,
        set(),
    ),
    (
        "Это слишком дорого",
        "operator", None, None,
        set(),
    ),
    (
        "",
        "client", None, "other",
        set(),
    ),
    (
        "Это слишком дорого",
        "REMOTE", None, "price",
        {"ER-PRICE"},
    ),
    (
        "Это слишком дорого",
        "MIC", None, None,
        set(),
    ),
]

correct = 0
times = []
client_times = []
operator_times = []

for i, (text, speaker, pad, expected, rules) in enumerate(tests):
    payload = {
        "call_id": f"slm-integration-{uuid.uuid4().hex[:8]}",
        "speaker": speaker,
        "text": text,
        "start": 0,
        "end": 3,
        "pad": pad,
        "confidence": 1.0 if pad else 0.0,
    }

    request = Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = perf_counter()

    with urlopen(request, timeout=30) as response:
        result = json.load(response)

    elapsed = (perf_counter() - start) * 1000
    times.append(elapsed)

    if speaker.lower() in ("client", "remote") and text.strip():
        client_times.append(elapsed)
    elif speaker.lower() in ("operator", "mic"):
        operator_times.append(elapsed)

    actual = result.get("intent")
    actual_rules = {
        hint["rule_id"] for hint in result["hints"]
    }

    ok = actual == expected and actual_rules == rules
    correct += ok

    print(f"\n{'OK' if ok else 'FAIL'} #{i+1} | {elapsed:.1f} ms")
    print(f"  Speaker: {speaker}")
    print(f"  Text: {text!r}")
    print(f"  Intent: {expected} -> {actual}")
    print(f"  Expected rules: {sorted(rules)}")
    print(f"  Actual rules:   {sorted(actual_rules)}")

print("\n=== INTEGRATION RESULTS ===")
print(f"Passed: {correct}/{len(tests)}")
print(f"Overall mean: {mean(times):.1f} ms")
print(f"Overall median: {median(times):.1f} ms")
print(f"Client mean: {mean(client_times):.1f} ms")
print(f"Operator mean: {mean(operator_times):.1f} ms")
print(f"Min: {min(times):.1f} ms")
print(f"Max: {max(times):.1f} ms")

raise SystemExit(0 if correct == len(tests) else 1)
