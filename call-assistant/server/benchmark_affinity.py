import os
import sys
import torch
from statistics import median, mean
from time import perf_counter
from intent_classifier import IntentClassifier

threads = int(sys.argv[1])

torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

classifier = IntentClassifier()

texts = [
    "Я хочу отключить интернет",
    "Это слишком дорого",
    "Спасибо за помощь",
]

print("CPU affinity:", sorted(os.sched_getaffinity(0)))
print("Threads:", torch.get_num_threads())

# Warm-up
for text in texts:
    classifier.classify(text)

times = []

for _ in range(5):
    for text in texts:
        start = perf_counter()
        classifier.classify(text)
        times.append((perf_counter() - start) * 1000)

print(f"Mean:   {mean(times):.1f} ms")
print(f"Median: {median(times):.1f} ms")
print(f"Min:    {min(times):.1f} ms")
print(f"Max:    {max(times):.1f} ms")
