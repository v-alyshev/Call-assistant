"""Связать фразы распознавания с окнами эмоций по времени.

У одного собеседника два потока на одних и тех же часах (секунды от начала
его аудио):
  - окна эмоций (4 с, шаг 2 с), у каждого своя точка PAD;
  - готовые фразы Whisper со start/end.
Для фразы берём все окна, которые с ней пересекаются, и усредняем их PAD
с весом = длина пересечения * уверенность окна.

Фраза печатается, когда окна эмоций «догнали» её конец (или при остановке),
чтобы не потерять последние окна. Вывод: одна JSON-строка на фразу.
"""
from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional

from pad_mapping import PADResult, average_pad


@dataclass
class Window:
    start: float
    end: float
    pad: PADResult


@dataclass
class Phrase:
    start: float
    end: float
    text: str


def default_emit(record: dict) -> None:
    print(json.dumps(record, ensure_ascii=False), flush=True)


class PhrasePADAligner:
    def __init__(self, speaker: str, emit: Callable[[dict], None] = default_emit,
                 keep_seconds: float = 60.0, min_confidence: float = 0.2, prosody_weight: float = 0.0):
        self.speaker = speaker
        self.prosody_weight = prosody_weight
        self.acoustic = []
        self.emit = emit
        self.keep_seconds = keep_seconds
        # Окна, где «другого» больше 1-min_confidence (тишина, шум), не берём.
        self.min_confidence = min_confidence
        self.windows: List[Window] = []
        self.pending: List[Phrase] = []
        self.emotion_clock = 0.0  # до какой секунды окна уже посчитаны
        self.lock = threading.Lock()

    # --- вызывается из потока эмоций
    def add_window(self, start: float, end: float, pad: PADResult) -> None:
        with self.lock:
            self.windows.append(Window(start, end, pad))
            self.emotion_clock = max(self.emotion_clock, end)
            cutoff = self.emotion_clock - self.keep_seconds
            self.windows = [w for w in self.windows if w.end >= cutoff]
            self._flush(force=False)

    def add_acoustic(self, windows) -> None:
        with self.lock:
            self.acoustic.extend(windows)
            if windows:
                cutoff = windows[-1].end - self.keep_seconds
                self.acoustic = [w for w in self.acoustic if w.end >= cutoff]

    # --- вызывается из потока распознавания (готовая фраза)
    def add_phrase(self, start: float, end: float, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self.lock:
            self.pending.append(Phrase(start, end, text))
            self._flush(force=False)

    def close(self) -> None:
        with self.lock:
            self._flush(force=True)

    # --- внутреннее
    def _flush(self, force: bool) -> None:
        still = []
        for ph in self.pending:
            if force or self.emotion_clock >= ph.end:
                self.emit(self._record(ph))
            else:
                still.append(ph)
        self.pending = still

    def _record(self, ph: Phrase) -> dict:
        usable = [w for w in self.windows if w.pad.confidence >= self.min_confidence]
        items = []
        for w in usable:
            overlap = min(w.end, ph.end) - max(w.start, ph.start)
            if overlap > 0:
                items.append((w.pad, overlap))
        if not items and usable:
            # Короткая фраза между окнами: берём ближайшее окно.
            mid = (ph.start + ph.end) / 2
            nearest = min(usable, key=lambda w: abs((w.start + w.end) / 2 - mid))
            items = [(nearest.pad, 1.0)]
        pad = average_pad(items) if items else None
        rec = {
            "speaker": self.speaker,
            "start": round(ph.start, 2),
            "end": round(ph.end, 2),
            "text": ph.text,
            "pad": None,
            "confidence": 0.0,
            "top_emotion": None,
            "windows": len(items),
        }
        if pad is not None:
            rec["pad"] = {"P": round(pad.P, 3), "A": round(pad.A, 3), "D": round(pad.D, 3)}
            overlaps = [(w, min(w.end, ph.end) - max(w.start, ph.start))
                        for w in self.acoustic if w.arousal is not None]
            overlaps = [(w, overlap) for w, overlap in overlaps if overlap > 0]
            if self.prosody_weight and overlaps:
                seconds = sum(o for _, o in overlaps)
                acoustic_a = sum(w.arousal * o for w, o in overlaps) / seconds
                coverage = min(1.0, seconds / (ph.end - ph.start))
                weight = self.prosody_weight * coverage
                rec["pad"]["A"] = round((1-weight)*pad.A + weight*acoustic_a, 3)
                rec["extra"] = {"prosody": {"arousal": round(acoustic_a, 3),
                    "wavlm_arousal": round(pad.A, 3), "coverage": round(coverage, 3),
                    "weight": round(weight, 3), "windows": len(overlaps),
                    "tempo_used": False}}
            rec["confidence"] = round(pad.confidence, 3)
            rec["top_emotion"] = pad.top
            rec["emotions"] = {k: round(v, 3) for k, v in pad.emotions.items()}
        return rec


def log(*a) -> None:
    """Служебные сообщения идут в stderr, чтобы stdout был чистым JSON."""
    print(*a, file=sys.stderr, flush=True)
