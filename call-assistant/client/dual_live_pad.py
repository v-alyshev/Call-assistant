#!/usr/bin/env python3
"""Живой режим: два входа (оператор MIC и клиент REMOTE). На каждую фразу
одна JSON-строка с текстом и координатами PAD. Основа: dual_live.py.

Запуск:
  .venv/bin/python dual_live_pad.py --mic-device mic --remote-device remote --sample-rate 48000
JSON идёт в stdout, служебные сообщения в stderr.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from whisper_live.client import StreamingTranscriptionClient

from pad_mapping import add_pad_args, make_estimator
from phrase_pad import PhrasePADAligner, log
from prosody_stream import add_prosody_args, make_prosody

TARGET_SR = 16_000


def to_mono_16k_int16(data: np.ndarray, source_rate: int) -> np.ndarray:
    x = np.asarray(data)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if source_rate != TARGET_SR:
        g = gcd(int(source_rate), TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, int(source_rate) // g)
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def callback_for(label, capture_q):
    def callback(indata, frames, time_info, status):
        if status:
            log(f"[{label}][DEVICE] {status}")
        block = indata[:, 0].copy() if indata.ndim == 2 else indata.copy()
        try:
            capture_q.put_nowait(block)
        except queue.Full:
            log(f"[{label}] capture queue full — block dropped")
    return callback


def dispatcher(label, capture_q, asr_q, emotion_q, source_rate, stop):
    while not stop.is_set() or not capture_q.empty():
        try:
            block = capture_q.get(timeout=0.2)
        except queue.Empty:
            continue
        pcm16k = to_mono_16k_int16(block, source_rate)
        for target, name in ((asr_q, "ASR"), (emotion_q, "EMOTION")):
            try:
                target.put_nowait(pcm16k)
            except queue.Full:
                # Внимание: при потере блока часы эмоций и Whisper немного разъедутся.
                log(f"[{label}] {name} queue full — block dropped")


def whisper_worker(label, q, aligner, args, stop):
    def committed(text, segments):
        seg = segments[0] if segments else {}
        try:
            start, end = float(seg.get("start", 0)), float(seg.get("end", 0))
        except (TypeError, ValueError):
            start = end = 0.0
        aligner.add_phrase(start, end, text)

    client = StreamingTranscriptionClient(
        args.host, args.port, lang=args.language, model=args.asr_model,
        on_session_started=lambda: log(f"[{label}][ASR] server ready"),
        on_partial_transcript=(lambda text, _: log(f"[{label}][~] {text}"))
        if args.show_partial else None,
        on_committed_transcript=committed,
        on_error=lambda error: log(f"[{label}][ASR ERROR] {error!r}"),
        on_close=lambda: log(f"[{label}][ASR] closed"),
    )
    try:
        with client:
            while not stop.is_set() or not q.empty():
                try:
                    pcm = q.get(timeout=0.2)
                except queue.Empty:
                    continue
                client.send(pcm.tobytes(), pcm_format="int16")
    except Exception as exc:
        log(f"[{label}][ASR FATAL] {exc!r}")


def emotion_worker(label, q, estimator, aligner, args, stop):
    prosody = make_prosody(args)
    win = max(1, int(args.emotion_window * TARGET_SR))
    hop = max(1, int(args.emotion_hop * TARGET_SR))
    buffer = np.empty(0, dtype=np.int16)
    samples_seen = 0
    next_report = win
    while not stop.is_set() or not q.empty():
        try:
            pcm = q.get(timeout=0.2)
        except queue.Empty:
            continue
        if prosody is not None:
            aligner.add_acoustic(prosody.feed(pcm))
        buffer = np.concatenate((buffer, pcm))
        samples_seen += len(pcm)
        if len(buffer) > win + hop:
            buffer = buffer[-(win + hop):]
        if samples_seen >= next_report and len(buffer) >= min(win, TARGET_SR * 2):
            frame = buffer[-win:] if len(buffer) >= win else buffer
            end_s = samples_seen / TARGET_SR
            start_s = max(0.0, end_s - len(frame) / TARGET_SR)
            try:
                r = estimator.estimate(frame.astype(np.float32) / 32768.0)
                aligner.add_window(start_s, end_s, r)
                if args.print_windows:
                    log(f"[{label}][PAD {start_s:.1f}-{end_s:.1f}s] P={r.P:+.2f} A={r.A:+.2f} "
                        f"D={r.D:+.2f} conf={r.confidence:.2f} top={r.top}")
            except Exception as exc:
                log(f"[{label}][EMOTION ERROR] {exc!r}")
            # Если не успеваем, пропускаем старые шаги, а не копим отставание.
            while next_report <= samples_seen:
                next_report += hop


def run_channel(label, device, args, estimator, stop):
    aligner = PhrasePADAligner(label, min_confidence=args.min_confidence,
                                     prosody_weight=args.prosody_weight if args.prosody else 0.0)
    capture_q = queue.Queue(maxsize=args.queue_blocks)
    asr_q = queue.Queue(maxsize=args.queue_blocks)
    emotion_q = queue.Queue(maxsize=args.queue_blocks)
    threads = (
        threading.Thread(target=dispatcher,
                         args=(label, capture_q, asr_q, emotion_q, args.sample_rate, stop), daemon=True),
        threading.Thread(target=whisper_worker, args=(label, asr_q, aligner, args, stop), daemon=True),
        threading.Thread(target=emotion_worker,
                         args=(label, emotion_q, estimator, aligner, args, stop), daemon=True),
    )
    for t in threads:
        t.start()
    stream = sd.InputStream(
        device=int(device) if str(device).isdigit() else device, samplerate=args.sample_rate, channels=1, dtype="int16",
        blocksize=max(1, int(args.block_seconds * args.sample_rate)),
        callback=callback_for(label, capture_q),
    )
    log(f"[{label}] opening device={device}, capture={args.sample_rate} Hz")
    return stream, threads, aligner


def main():
    p = argparse.ArgumentParser(description="WhisperLive + WavLM -> фраза и PAD, два входа")
    p.add_argument("--mic-device", required=True)
    p.add_argument("--remote-device", required=True)
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--block-seconds", type=float, default=0.2)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9090)
    p.add_argument("--language", default="ru")
    p.add_argument("--asr-model", default="small")
    p.add_argument("--emotion-window", type=float, default=4.0)
    p.add_argument("--emotion-hop", type=float, default=2.0)
    p.add_argument("--queue-blocks", type=int, default=50)
    p.add_argument("--show-partial", action="store_true")
    add_pad_args(p)
    add_prosody_args(p)
    args = p.parse_args()

    log("Загрузка модели эмоций (один раз)...")
    estimator = make_estimator(args)
    stop = threading.Event()
    streams, workers, aligners = [], [], []
    try:
        for label, device in (("MIC", args.mic_device), ("REMOTE", args.remote_device)):
            stream, threads, aligner = run_channel(label, device, args, estimator, stop)
            streams.append(stream)
            workers.extend(threads)
            aligners.append(aligner)
        for s in streams:
            s.start()
        log("Работает. Ctrl+C для остановки.")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        log("\nОстановка...")
    finally:
        stop.set()
        for s in streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        for t in workers:
            t.join(timeout=3.0)
        for a in aligners:
            a.close()


if __name__ == "__main__":
    main()
