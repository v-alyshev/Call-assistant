"""Перевод вероятностей эмоций WavLM-DUSHA в точку PAD.

PAD = три оси:
  P (pleasure)  приятность    -1 .. +1
  A (arousal)   возбуждение   -1 .. +1
  D (dominance) контроль      -1 .. +1

Идея: у каждой эмоции DUSHA есть «вершина» в PAD. Точка окна = среднее этих
вершин, взвешенное по вероятностям модели. Класс «другое» (4) в PAD не
переводим: убираем его и перенормируем остальные. Его вероятность идёт в
поле confidence: чем больше «другого» (тишина, шум), тем меньше доверия.

Модуль заменяемый: всё, что ниже по пайплайну, получает только PADResult.
Когда появится модель, которая сразу выдаёт PAD, достаточно сделать свой
класс с методом estimate(frame) -> PADResult (см. PADEstimator).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

# Индексы классов DUSHA (как в config модели: LABEL_0 ... LABEL_4)
NEUTRAL, ANGRY, POSITIVE, SAD, OTHER = 0, 1, 2, 3, 4
CLASS_NAMES = {
    NEUTRAL: "neutral",
    ANGRY: "angry",
    POSITIVE: "positive",
    SAD: "sad",
    OTHER: "other",
}

# Вершины (P, A, D).
# P и A: ENRuN (русские оценки слов-эмоций, шкала 1..7 -> (x-4)/3).
# D: Мехрабиан (в ENRuN оси контроля нет). Нейтрально = 0,0,0.
DEFAULT_VERTICES: Dict[int, Tuple[float, float, float]] = {
    NEUTRAL:  (0.00, 0.00, 0.00),
    ANGRY:    (-0.55, 0.53, 0.25),
    POSITIVE: (0.74, 0.62, 0.10),
    SAD:      (-0.46, 0.08, -0.50),
}


@dataclass
class PADResult:
    P: float
    A: float
    D: float
    # 0..1: доля вероятности, которая пошла в точку (1 - p("другое")).
    confidence: float
    # Вероятности классов, как их выдала модель (для отладки и логов).
    emotions: Dict[str, float] = field(default_factory=dict)
    top: str = ""

    def as_dict(self, ndigits: int = 3) -> dict:
        d = asdict(self)
        for k in ("P", "A", "D", "confidence"):
            d[k] = round(d[k], ndigits)
        d["emotions"] = {k: round(v, ndigits) for k, v in self.emotions.items()}
        return d


class PADEstimator(Protocol):
    """Любой модуль эмоций: на вход окно звука 16 кГц, на выход PADResult."""

    def estimate(self, waveform_f32: np.ndarray) -> PADResult: ...


def label_to_index(label, fallback: int) -> int:
    """'LABEL_3' -> 3; 'sad' -> 3; иначе индекс выхода модели."""
    s = str(label).strip().lower()
    m = re.fullmatch(r"label_(\d+)", s)
    if m:
        return int(m.group(1))
    for idx, name in CLASS_NAMES.items():
        if s == name:
            return idx
    return fallback


class EmotionToPAD:
    """Вероятности классов -> точка PAD.

    top_n: брать только N самых вероятных эмоций (без «другого»).
           None = все. 1 = просто вершина самой вероятной эмоции.
    min_prob: эмоции с вероятностью ниже порога не учитываются.
    """

    def __init__(
        self,
        vertices: Optional[Dict[int, Sequence[float]]] = None,
        top_n: Optional[int] = None,
        min_prob: float = 0.0,
    ):
        self.vertices = {int(k): tuple(map(float, v))
                         for k, v in (vertices or DEFAULT_VERTICES).items()}
        self.top_n = top_n if top_n and top_n > 0 else None
        self.min_prob = float(min_prob)

    @classmethod
    def from_json(cls, path: str, **kw) -> "EmotionToPAD":
        """Файл вида {"0": [0,0,0], "1": [-0.55, 0.53, 0.25], ...}."""
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return cls(vertices={int(k): v for k, v in raw.items()}, **kw)

    def map(self, probs: Dict[int, float]) -> PADResult:
        """probs: {индекс класса: вероятность}, сумма ~1."""
        emotions = {CLASS_NAMES.get(i, str(i)): float(p) for i, p in probs.items()}
        top = max(emotions, key=emotions.get) if emotions else ""

        mapped = [(i, float(p)) for i, p in probs.items()
                  if i in self.vertices and p >= self.min_prob]
        mapped.sort(key=lambda t: t[1], reverse=True)
        if self.top_n:
            mapped = mapped[: self.top_n]

        mass = sum(p for _, p in mapped)
        confidence = float(np.clip(1.0 - probs.get(OTHER, 0.0), 0.0, 1.0))
        if mass <= 1e-9:
            return PADResult(0.0, 0.0, 0.0, 0.0, emotions, top)

        pad = np.zeros(3)
        for i, p in mapped:
            pad += (p / mass) * np.asarray(self.vertices[i])
        return PADResult(float(pad[0]), float(pad[1]), float(pad[2]),
                         confidence, emotions, top)


def average_pad(items: List[Tuple[PADResult, float]]) -> Optional[PADResult]:
    """Взвешенное среднее нескольких точек. Вес = weight * confidence."""
    num = np.zeros(3)
    den = 0.0
    conf_num = 0.0
    w_total = 0.0
    emo_acc: Dict[str, float] = {}
    for r, w in items:
        w_eff = w * r.confidence
        num += w_eff * np.array([r.P, r.A, r.D])
        den += w_eff
        conf_num += w * r.confidence
        w_total += w
        for k, v in r.emotions.items():
            emo_acc[k] = emo_acc.get(k, 0.0) + w * v
    if w_total <= 0:
        return None
    emotions = {k: v / w_total for k, v in emo_acc.items()}
    top = max(emotions, key=emotions.get) if emotions else ""
    if den <= 1e-9:
        return PADResult(0.0, 0.0, 0.0, 0.0, emotions, top)
    p = num / den
    return PADResult(float(p[0]), float(p[1]), float(p[2]),
                     conf_num / w_total, emotions, top)


class WavLMPADEstimator:
    """Нынешний вариант: WavLM-DUSHA (классы) + маппинг в PAD."""

    def __init__(self, model_id: str, device: str, mapper: EmotionToPAD,
                 feature_extractor_id: str = "microsoft/wavlm-base"):
        import threading
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._torch = torch
        self.device = torch.device(device)
        # У модели DUSHA нет своего файла подготовки звука, берём у исходной.
        self.extractor = AutoFeatureExtractor.from_pretrained(feature_extractor_id)
        self.model = AutoModelForAudioClassification.from_pretrained(model_id)
        self.model.to(self.device).eval()
        id2label = self.model.config.id2label
        self.index_of = {int(i): label_to_index(id2label.get(int(i), i), int(i))
                         for i in id2label}
        self.mapper = mapper
        self.lock = threading.Lock()

    def estimate(self, waveform_f32: np.ndarray) -> PADResult:
        inputs = self.extractor(waveform_f32.astype(np.float32), sampling_rate=16000,
                                return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.lock, self._torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            probs = self._torch.softmax(logits, dim=-1).cpu().numpy()
        by_class = {self.index_of.get(i, i): float(p) for i, p in enumerate(probs)}
        return self.mapper.map(by_class)


# --- общие параметры командной строки для обоих скриптов
DEFAULT_DUSHA = "xbgoose/wavlm-base-speech-emotion-recognition-russian-dusha-finetuned"


def add_pad_args(p) -> None:
    p.add_argument("--dus-model", default=DEFAULT_DUSHA)
    p.add_argument("--dus-device", default=None, help="cuda или cpu (по умолчанию cuda, если есть)")
    p.add_argument("--pad-top-n", type=int, default=0,
                   help="брать только N самых вероятных эмоций (0 = все)")
    p.add_argument("--pad-min-prob", type=float, default=0.0,
                   help="не учитывать эмоции с вероятностью ниже порога")
    p.add_argument("--pad-vertices", default=None,
                   help="JSON-файл со своими вершинами {\"0\": [P,A,D], ...}")
    p.add_argument("--min-confidence", type=float, default=0.2,
                   help="окна, где «другое» > 1-порог (тишина), не учитываются")
    p.add_argument("--print-windows", action="store_true",
                   help="печатать PAD каждого окна эмоций (в stderr)")


def make_estimator(args) -> WavLMPADEstimator:
    import torch
    device = args.dus_device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = dict(top_n=args.pad_top_n or None, min_prob=args.pad_min_prob)
    mapper = (EmotionToPAD.from_json(args.pad_vertices, **kw)
              if args.pad_vertices else EmotionToPAD(**kw))
    return WavLMPADEstimator(args.dus_model, device, mapper)
