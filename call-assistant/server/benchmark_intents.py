import torch
from time import perf_counter
from intent_classifier import IntentClassifier

classifier = IntentClassifier()

texts = [
    "Я хочу отключить интернет",
    "Это слишком дорого",
    "Спасибо за помощь",
]

print("Default threads:", torch.get_num_threads())

for threads in [1, 2, 4, 6, 8, 12, 16]:
    torch.set_num_threads(threads)

    classifier.classify(texts[0])

    start = perf_counter()

    for _ in range(3):
        for text in texts:
            classifier.classify(text)

    elapsed = (perf_counter() - start) / 9
    print(f"Threads: {threads:2d} | {elapsed * 1000:.1f} ms")
