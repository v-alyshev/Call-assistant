import json
from urllib.request import Request, urlopen
from datetime import datetime
from time import perf_counter

URL = "http://127.0.0.1:8000/api/analyze"

tests = [
    (
        "Мне больше не нужны ваши услуги",
        "client", 0.0, 0.0,
        {"ER-CANCEL"},
    ),
    (
        "Это слишком дорого",
        "client", 0.0, 0.0,
        {"ER-PRICE"},
    ),
    (
        "Я хочу отменить подписку",
        "client", -0.8, 0.8,
        {"ER-CANCEL", "ER-CANCEL-ANGRY", "ER-ANGRY"},
    ),
    (
        "Я не хочу отменять подписку",
        "client", 0.0, 0.0,
        set(),
    ),
    (
        "Это слишком дорого",
        "operator", 0.0, 0.0,
        set(),
    ),
]

passed = 0

for text, speaker, p, a, expected in tests:
    payload = {
        "current_turn": {
            "text": text,
            "speaker": speaker,
            "timestamp": datetime.now().isoformat(),
            "emotion": {
                "pleasure": p,
                "arousal": a,
                "dominance": 0.0,
            },
        },
        "dialog_history": [],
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

    actual = {
        rule["rule_id"]
        for rule in result["data"]["activated_rules"]
    }

    ok = result["success"] and actual == expected
    passed += ok

    print(f"{'OK' if ok else 'FAIL'} | {elapsed:.1f} ms")
    print(f"  Text: {text}")
    print(f"  Speaker: {speaker}")
    print(f"  Expected: {sorted(expected)}")
    print(f"  Actual:   {sorted(actual)}")

print(f"\nPassed: {passed}/{len(tests)}")

raise SystemExit(0 if passed == len(tests) else 1)
