import torch
from collections import Counter
from time import perf_counter
from statistics import mean, median
from intent_classifier import IntentClassifier

torch.set_num_threads(6)
torch.set_num_interop_threads(1)

dataset = {
    "cancel": [
        "Расторгните со мной договор",
        "Отключите все платные услуги",
        "Я больше не буду вашим клиентом",
        "Закройте мой лицевой счёт",
        "Хочу отказаться от обслуживания",
        "Уберите эту подписку",
        "Больше не продлевайте мой абонемент",
        "Мне этот тариф больше не нужен",
        "Я решил уйти от вашего оператора",
        "Прекратите действие моего договора",
        "Не желаю больше пользоваться сервисом",
        "Отпишите меня от этой услуги",
        "Хочу прекратить сотрудничество",
        "Давайте аннулируем подписку",
        "Мне нужно отключить домашний интернет",
        "Не продлевайте договор на следующий месяц",
        "Уберите дополнительный пакет каналов",
        "Я окончательно решил отказаться",
        "Можно закрыть мою подписку?",
        "Удалите мой платный пакет",
    ],
    "price": [
        "Почему у вас такие высокие расценки?",
        "Я рассчитывал на меньшую сумму",
        "Ваш тариф мне не по карману",
        "Неоправданно высокая абонентская плата",
        "Я переплачиваю за этот пакет",
        "Можно сделать подешевле?",
        "Слишком много денег за такой сервис",
        "У другого оператора тариф выгоднее",
        "Неужели нельзя снизить цену?",
        "Мой бюджет этого не позволяет",
        "Стоимость совершенно неадекватная",
        "Я не согласен с такой суммой",
        "За что вы берёте столько денег?",
        "Раньше было намного доступнее",
        "Мне накладно оплачивать этот тариф",
        "Предложите что-нибудь более бюджетное",
        "С такими ценами я не потяну",
        "Не хочу переплачивать за интернет",
        "Ценник у вас просто космический",
        "Эта услуга не стоит таких денег",
    ],
    "other": [
        "Подскажите номер моего договора",
        "Интернет сегодня плохо работает",
        "Как пополнить баланс?",
        "Я хочу подключить телевидение",
        "Когда приедет мастер?",
        "Спасибо, вы мне очень помогли",
        "Не надо отключать мой тариф",
        "Цена вполне разумная",
        "Сколько я должен заплатить?",
        "Где посмотреть историю платежей?",
        "Переключите меня на специалиста",
        "Я уже оплатил счёт",
        "Можно узнать условия договора?",
        "Меня всё устраивает",
        "Я не собираюсь уходить от вас",
        "Почему пропала связь?",
        "Как изменить пароль?",
        "У меня вопрос по начислениям",
        "Хочу узнать остаток трафика",
        "Нет, спасибо, больше вопросов нет",
    ],
}

labels = list(dataset)
matrix = Counter()
times = []
errors = []

start = perf_counter()
classifier = IntentClassifier()
print(f"Model loaded: {perf_counter() - start:.3f}s")

# Warm-up
classifier.classify("Добрый вечер")

for expected, texts in dataset.items():
    for text in texts:
        start = perf_counter()
        actual = classifier.classify(text)
        elapsed = (perf_counter() - start) * 1000

        times.append(elapsed)
        matrix[expected, actual] += 1

        if expected != actual:
            errors.append((text, expected, actual))

total = len(times)
correct = sum(matrix[label, label] for label in labels)

print("\n=== ERRORS ===")
for text, expected, actual in errors:
    print(f"{text}: {expected} -> {actual}")

print("\n=== CONFUSION MATRIX ===")
print(f"{'Expected':10s}", *[f"{x:>8s}" for x in labels])
for expected in labels:
    print(
        f"{expected:10s}",
        *[f"{matrix[expected, actual]:8d}" for actual in labels]
    )

print("\n=== METRICS ===")
f1_scores = []

for label in labels:
    tp = matrix[label, label]
    fp = sum(matrix[x, label] for x in labels if x != label)
    fn = sum(matrix[label, x] for x in labels if x != label)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    f1_scores.append(f1)

    print(
        f"{label:8s} | "
        f"Precision: {precision:.2%} | "
        f"Recall: {recall:.2%} | "
        f"F1: {f1:.2%}"
    )

print(f"\nAccuracy: {correct}/{total} ({correct/total:.2%})")
print(f"Macro F1: {mean(f1_scores):.2%}")
print(f"Mean latency: {mean(times):.1f} ms")
print(f"Median latency: {median(times):.1f} ms")
print(f"Min latency: {min(times):.1f} ms")
print(f"Max latency: {max(times):.1f} ms")
