#!/usr/bin/env python3
"""Проверка на двух WAV (оператор и клиент): на каждую фразу одна JSON-строка
с текстом и координатами PAD. Основа: dual_wav_test.py преподавателя.

Запуск:
  .venv/bin/python dual_wav_pad.py --mic operator.wav --remote client.wav > phrases.jsonl
JSON идёт в stdout, служебные сообщения в stderr.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time

import numpy as np
import soundfile as sf
from whisper_live.client import StreamingTranscriptionClient

from pad_mapping import add_pad_args, make_estimator
from phrase_pad import PhrasePADAligner, log
from prosody_stream import add_prosody_args, make_prosody

SR = 16000


def load_pcm(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        audio = resample_poly(audio, SR // g, int(sr) // g)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


def emotion_worker(label, q, estimator, aligner, args, stop_event):
    """Скользящее окно: 4 с каждые 2 с. Каждое окно -> точка PAD."""
    prosody = make_prosody(args)
    win = int(args.emotion_window * SR)
    hop = int(args.emotion_hop * SR)
    ring = np.empty(0, dtype=np.float32)
    next_at = win
    consumed = 0
    while not stop_event.is_set() or not q.empty():
        try:
            chunk = q.get(timeout=0.2)
        except queue.Empty:
            continue
        if prosody is not None:
            aligner.add_acoustic(prosody.feed(chunk))
        ring = np.concatenate((ring, chunk.astype(np.float32) / 32768.0))
        consumed += len(chunk)
        if len(ring) > win + hop:
            ring = ring[-(win + hop):]
        while consumed >= next_at and len(ring) >= min(win, 2 * SR):
            frame = ring[-win:] if len(ring) >= win else ring
            end = consumed / SR
            start = max(0.0, end - len(frame) / SR)
            try:
                r = estimator.estimate(frame)
                aligner.add_window(start, end, r)
                if args.print_windows:
                    log(f"[{label}][PAD {start:.1f}-{end:.1f}s] P={r.P:+.2f} A={r.A:+.2f} "
                        f"D={r.D:+.2f} conf={r.confidence:.2f} top={r.top}")
            except Exception as e:
                log(f"[{label}][EMOTION ERROR] {e!r}")
            next_at += hop
    # Хвост файла короче шага: досчитать последнее окно.
    if consumed > next_at - hop and len(ring) >= SR:
        frame = ring[-win:]
        end = consumed / SR
        try:
            aligner.add_window(max(0.0, end - len(frame) / SR), end, estimator.estimate(frame))
        except Exception as e:
            log(f"[{label}][EMOTION ERROR] {e!r}")


def asr_worker(label, audio, args, emotion_q, aligner, errors):
    def committed(text, segments):
        seg = segments[0] if segments else {}
        try:
            start, end = float(seg.get("start", 0)), float(seg.get("end", 0))
        except (TypeError, ValueError):
            start = end = 0.0
        aligner.add_phrase(start, end, text)

    def partial(text, _):
        if args.show_partial:
            log(f"[{label}][~] {text}")

    client = StreamingTranscriptionClient(
        args.host, args.port, lang=args.language, model=args.asr_model,
        on_partial_transcript=partial, on_committed_transcript=committed,
        on_error=lambda e: (log(f"[{label}][ASR ERROR] {e!r}"), errors.append((label, repr(e)))),
    )
    step = max(1, int(SR * args.chunk_seconds))
    try:
        with client:
            for i in range(0, len(audio), step):
                chunk = audio[i:i + step]
                client.send(chunk.tobytes(), pcm_format="int16")
                # Блокирующая очередь: на файлах окна эмоций не теряем.
                emotion_q.put(chunk.copy())
                time.sleep(len(chunk) / SR)
            # Дать серверу дописать последние фразы.
            time.sleep(args.tail_seconds)
    except Exception as e:
        errors.append((label, repr(e)))
        log(f"[{label}][ASR ERROR] {e!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--language", default="ru")
    ap.add_argument("--asr-model", default="small")
    ap.add_argument("--chunk-seconds", type=float, default=1.0)
    ap.add_argument("--tail-seconds", type=float, default=3.0)
    ap.add_argument("--emotion-window", type=float, default=4.0)
    ap.add_argument("--emotion-hop", type=float, default=2.0)
    ap.add_argument("--queue-size", type=int, default=40)
    ap.add_argument("--show-partial", action="store_true")
    add_pad_args(ap)
    add_prosody_args(ap)
    args = ap.parse_args()

    log(f"Загрузка модели эмоций: {args.dus_model}")
    estimator = make_estimator(args)
    errors, jobs = [], []
    for label, path in (("MIC", args.mic), ("REMOTE", args.remote)):
        audio = load_pcm(path)
        aligner = PhrasePADAligner(label, min_confidence=args.min_confidence,
                                     prosody_weight=args.prosody_weight if args.prosody else 0.0)
        q = queue.Queue(maxsize=args.queue_size)
        stop = threading.Event()
        t_emo = threading.Thread(target=emotion_worker,
                                 args=(label, q, estimator, aligner, args, stop))
        t_asr = threading.Thread(target=asr_worker,
                                 args=(label, audio, args, q, aligner, errors))
        jobs.append((t_asr, t_emo, stop, aligner))
    for t_asr, t_emo, _, _ in jobs:
        t_emo.start()
        t_asr.start()
    for t_asr, t_emo, stop, aligner in jobs:
        t_asr.join()
        stop.set()
        t_emo.join()
        aligner.close()
    if errors:
        log("Закончено с ошибками:", errors)


if __name__ == "__main__":
    main()
