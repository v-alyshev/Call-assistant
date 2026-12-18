import torch
from time import perf_counter
from intent_classifier import IntentClassifier

torch.set_num_threads(6)
torch.set_num_interop_threads(1)

tests = [
    ("Я хочу отменить подписку", "cancel"),
    ("Мне больше не нужны ваши услуги", "cancel"),
    ("Прекратите обслуживание моего номера", "cancel"),
    ("Это слишком дорого", "price"),
    ("Я не готов столько платить", "price"),
    ("У конкурентов намного дешевле", "price"),
    ("Спасибо за помощь", "other"),
    ("Когда подключат интернет?", "other"),
    ("Я не хочу отменять подписку", "other"),
    ("Меня устраивает стоимость", "other"),
    ("Какая цена вашего тарифа?", "other"),
    ("Здравствуйте", "other"),
]

variants = [
    "пожаловаться на высокую стоимость",
    "возразить против стоимости услуги",
    "выразить недовольство ценой",
    "оспорить стоимость услуги",
    "снизить стоимость услуги",
    "получить более выгодную цену",
    "сообщить, что цена слишком высокая",
    "выразить несогласие с ценой услуги",
    "обсудить неприемлемую стоимость услуги",
]

classifier = IntentClassifier()
original = dict(classifier.LABELS)

results = []

for variant in variants:
    classifier.LABELS = {
        label if intent != "price" else variant: intent
        for label, intent in original.items()
    }

    classifier.classify(tests[0][0])

    correct = 0
    price_correct = 0
    false_price = 0
    errors = []

    start = perf_counter()

    for text, expected in tests:
        actual = classifier.classify(text)
        correct += actual == expected
        price_correct += (
            expected == "price" and actual == "price"
        )
        false_price += (
            expected != "price" and actual == "price"
        )

        if actual != expected:
            errors.append(f"{text}: {expected} -> {actual}")

    latency = (perf_counter() - start) / len(tests)

    results.append((
        correct, price_correct, false_price,
        latency, variant
    ))

    print(f"\nLabel: {variant}")
    print(f"Accuracy: {correct}/12")
    print(f"Price recall: {price_correct}/3")
    print(f"False price: {false_price}")
    print(f"Latency: {latency * 1000:.1f} ms")

    for error in errors:
        print("  FAIL:", error)

print("\n=== RANKING ===")

for correct, price, fp, latency, label in sorted(
    results,
    key=lambda r: (-r[0], r[2], -r[1], r[3])
):
    print(
        f"{correct}/12 | price {price}/3 | "
        f"FP {fp} | {latency*1000:.1f} ms | {label}"
    )
