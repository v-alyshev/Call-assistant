import torch
from transformers import pipeline


class IntentClassifier:
    LABELS = {
        "отказаться от услуги": "cancel",
        "выразить недовольство ценой": "price",
    }

    def __init__(
        self,
        model_name="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        device="cpu",
        cancel_threshold=0.35,
        price_threshold=0.60,
    ):
        self.thresholds = {
            "cancel": cancel_threshold,
            "price": price_threshold,
        }

        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )

    @torch.inference_mode()
    def classify_scores(self, text: str) -> dict[str, float]:
        if not text.strip():
            return {"cancel": 0.0, "price": 0.0}

        result = self.classifier(
            text,
            candidate_labels=list(self.LABELS),
            hypothesis_template="Клиент хочет {}.",
            multi_label=True,
            batch_size=2,
        )

        return {
            self.LABELS[label]: float(score)
            for label, score in zip(
                result["labels"], result["scores"]
            )
        }

    def classify(self, text: str) -> str:
        scores = self.classify_scores(text)

        candidates = {
            label: score
            for label, score in scores.items()
            if score >= self.thresholds[label]
        }

        if not candidates:
            return "other"

        return max(candidates, key=candidates.get)
