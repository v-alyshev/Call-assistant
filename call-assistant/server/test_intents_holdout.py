from time import perf_counter
from statistics import mean, median
import torch

from intent_classifier import IntentClassifier

dataset = [
    # cancel
    ("Оформите прекращение оказания услуг", "cancel"),
    ("Хочу закрыть договор с вашей компанией", "cancel"),
    ("Снимите с моего номера эту опцию", "cancel"),
    ("Я перехожу к другому провайдеру", "cancel"),
    ("Прошу аннулировать мой абонемент", "cancel"),
    ("Не хочу дальше пользоваться вашим интернетом", "cancel"),
    ("Как мне расторгнуть соглашение?", "cancel"),
    ("Остановите автоматическое продление подписки", "cancel"),
    ("Хватит, отключайте мой пакет", "cancel"),
    ("Мне нужно прекратить обслуживание", "cancel"),

    # price
    ("Абонентская плата стала неподъёмной", "price"),
    ("За такие деньги я ожидал большего", "price"),
    ("Ваши расценки меня совершенно не устраивают", "price"),
    ("Почему я должен платить так много?", "price"),
    ("Не могли бы вы предложить тариф дешевле?", "price"),
    ("Это выходит за рамки моего бюджета", "price"),
    ("Сумма в квитанции слишком большая", "price"),
    ("Такая стоимость ничем не оправдана", "price"),
    ("Я не могу себе позволить такие расходы", "price"),
    ("Аналогичные услуги стоят гораздо меньше", "price"),

    # other
    ("Не отключайте интернет до моего возвращения", "other"),
    ("Уточните дату следующего списания", "other"),
    ("Сколько стоит подключение телевидения?", "other"),
    ("Мне нужно восстановить доступ к кабинету", "other"),
    ("Я доволен своим нынешним тарифом", "other"),
    ("Почему скорость интернета упала?", "other"),
    ("Пришлите мне копию договора", "other"),
    ("Я передумал расторгать договор", "other"),
    ("Можно оплатить услуги банковской картой?", "other"),
    ("Благодарю за оперативное решение вопроса", "other"),
]

torch.set_num_threads(6)
torch.set_num_interop_threads(1)

classifier = IntentClassifier()
classifier.classify("Добрый день")

labels = ["cancel", "price", "other"]
matrix = {
    expected: {actual: 0 for actual in labels}
    for expected in labels
}

times = []
correct = 0

for text, expected in dataset:
    start = perf_counter()
    actual = classifier.classify(text)
    times.append((perf_counter() - start) * 1000)

    matrix[expected][actual] += 1
    correct += actual == expected

    if actual != expected:
        print(f"FAIL | {expected} -> {actual} | {text}")

print("\n=== CONFUSION MATRIX ===")
print("Expected / Predicted:", labels)

for label in labels:
    print(label, [matrix[label][x] for x in labels])

f1_scores = []

print("\n=== CLASS METRICS ===")

for label in labels:
    tp = matrix[label][label]
    fp = sum(matrix[x][label] for x in labels if x != label)
    fn = sum(matrix[label][x] for x in labels if x != label)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    f1_scores.append(f1)

    print(
        f"{label}: "
        f"Precision={precision:.2%}, "
        f"Recall={recall:.2%}, "
        f"F1={f1:.2%}"
    )

print("\n=== HOLDOUT RESULTS ===")
print(f"Accuracy: {correct}/{len(dataset)} ({correct/len(dataset):.2%})")
print(f"Macro F1: {mean(f1_scores):.2%}")
print(f"Mean latency: {mean(times):.1f} ms")
print(f"Median latency: {median(times):.1f} ms")
print(f"Min latency: {min(times):.1f} ms")
print(f"Max latency: {max(times):.1f} ms")
