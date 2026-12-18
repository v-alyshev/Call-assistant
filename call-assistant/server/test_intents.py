from time import perf_counter
from intent_classifier import IntentClassifier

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

print("Loading model...")
load_start = perf_counter()
classifier = IntentClassifier()
print(f"Model loaded in {perf_counter() - load_start:.3f}s")

correct = 0
total_time = 0

for text, expected in tests:
    start = perf_counter()
    actual = classifier.classify(text)
    elapsed = perf_counter() - start

    ok = actual == expected
    correct += ok
    total_time += elapsed

    print(f"{'OK' if ok else 'FAIL'} | {elapsed:.3f}s")
    print(f"  Text: {text}")
    print(f"  Expected: {expected}, actual: {actual}")

print(f"\nAccuracy: {correct}/{len(tests)}")
print(f"Average latency: {total_time / len(tests):.3f}s")
