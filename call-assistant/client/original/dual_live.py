#!/usr/bin/env python3
"""Live dual-channel ASR + speech-emotion recognition.

MIC and REMOTE are independent physical/virtual inputs. Each source gets its own
WhisperLive WebSocket session and its own DUSHA analysis queue. No diarization.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
from math import gcd

import numpy as np
import sounddevice as sd
import torch
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from whisper_live.client import StreamingTranscriptionClient

TARGET_SR = 16_000
DEFAULT_DUSHA = (
    "xbgoose/wavlm-base-speech-emotion-recognition-russian-dusha-finetuned"
)


def to_mono_16k_int16(data: np.ndarray, source_rate: int) -> np.ndarray:
    """Convert callback data to mono 16-kHz PCM int16."""
    x = np.asarray(data)
    if x.ndim == 2:
        # InputStream is configured mono, but defensively handle multi-channel.
        x = x.astype(np.float32).mean(axis=1)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    else:
        x = x.astype(np.float32)
    if source_rate != TARGET_SR:
        g = gcd(int(source_rate), TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, int(source_rate) // g)
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


class EmotionModel:
    """Single shared model instance; independent rolling windows per channel."""
    def __init__(self, model_id: str, device: str):
        self.device = torch.device(device)
        self.processor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")
        self.model = AutoModelForAudioClassification.from_pretrained(model_id)
        self.model.to(self.device).eval()
        self.labels = self.model.config.id2label
        self.lock = threading.Lock()

    def classify(self, pcm: np.ndarray):
        waveform = pcm.astype(np.float32) / 32768.0
        inputs = self.processor(
            waveform, sampling_rate=TARGET_SR, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.lock, torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        order = np.argsort(probs)[::-1][:3]
        return [(str(self.labels.get(int(i), i)), float(probs[i])) for i in order]


def callback_for(label: str, capture_q: queue.Queue):
    """PortAudio callback: only copy/enqueue; never run inference or network I/O."""
    def callback(indata, frames, time_info, status):
        if status:
            print(f"[{label}][DEVICE] {status}", flush=True)
        block = indata[:, 0].copy() if indata.ndim == 2 else indata.copy()
        try:
            capture_q.put_nowait(block)
        except queue.Full:
            print(f"[{label}] capture queue full — block dropped", flush=True)
    return callback


def dispatcher(label, capture_q, asr_q, emotion_q, source_rate, stop):
    """Fan captured blocks to ASR and emotion queues outside PortAudio callback."""
    while not stop.is_set() or not capture_q.empty():
        try:
            block = capture_q.get(timeout=0.2)
        except queue.Empty:
            continue
        # Sounddevice may capture at 44.1/48 kHz; both model paths require
        # mono 16-kHz samples. Resample once, then fan out identical PCM.
        pcm16k = to_mono_16k_int16(block, source_rate)
        for target, name in ((asr_q, "ASR"), (emotion_q, "DUSHA")):
            try:
                target.put_nowait(pcm16k)
            except queue.Full:
                print(f"[{label}] {name} queue full — block dropped", flush=True)


def whisper_worker(label, q, args, stop):
    client = StreamingTranscriptionClient(
        args.host, args.port,
        lang=args.language,
        model=args.asr_model,
        on_session_started=lambda: print(f"[{label}][ASR] server ready", flush=True),
        on_partial_transcript=lambda text, _: print(
            f"[{label}][ASR ~] {text}", flush=True
        ),
        on_committed_transcript=lambda text, _: print(
            f"[{label}][ASR ✓] {text}", flush=True
        ),
        on_error=lambda error: print(f"[{label}][ASR ERROR] {error!r}", flush=True),
        on_close=lambda: print(f"[{label}][ASR] closed", flush=True),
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
        print(f"[{label}][ASR FATAL] {exc!r}", flush=True)


def emotion_worker(label, q, model, args, stop):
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
        buffer = np.concatenate((buffer, pcm))
        samples_seen += len(pcm)
        # Retain enough audio for the next overlapping analysis frame.
        if len(buffer) > win + hop:
            buffer = buffer[-(win + hop):]
        if samples_seen >= next_report and len(buffer) >= min(win, TARGET_SR * 2):
            frame = buffer[-win:] if len(buffer) >= win else buffer
            end_s = samples_seen / TARGET_SR
            start_s = max(0.0, end_s - len(frame) / TARGET_SR)
            try:
                predictions = model.classify(frame)
                text = ", ".join(f"{name}:{score:.2f}" for name, score in predictions)
                print(f"[{label}][EMOTION {start_s:.1f}-{end_s:.1f}s] {text}", flush=True)
            except Exception as exc:
                print(f"[{label}][DUSHA ERROR] {exc!r}", flush=True)
            next_report += hop


def run_channel(label, device, args, emotion_model, stop):
    # Separate bounded queues preserve channel isolation.
    capture_q = queue.Queue(maxsize=args.queue_blocks)
    asr_q = queue.Queue(maxsize=args.queue_blocks)
    emotion_q = queue.Queue(maxsize=args.queue_blocks)
    dispatch = threading.Thread(
        target=dispatcher, args=(label, capture_q, asr_q, emotion_q, args.sample_rate, stop), daemon=True
    )
    asr = threading.Thread(
        target=whisper_worker, args=(label, asr_q, args, stop), daemon=True
    )
    emotion = threading.Thread(
        target=emotion_worker, args=(label, emotion_q, emotion_model, args, stop), daemon=True
    )
    dispatch.start()
    asr.start()
    emotion.start()

    blocksize = max(1, int(args.block_seconds * args.sample_rate))
    stream = sd.InputStream(
        device=int(device) if str(device).isdigit() else device,
        samplerate=args.sample_rate,
        channels=1,
        dtype="int16",
        blocksize=blocksize,
        callback=callback_for(label, capture_q),
    )
    print(f"[{label}] opening device={device}, capture={args.sample_rate} Hz", flush=True)
    return stream, (dispatch, asr, emotion)


def main():
    p = argparse.ArgumentParser(description="WhisperLive + DUSHA on two separate audio inputs")
    p.add_argument("--mic-device", required=True, help="sounddevice input device index/name")
    p.add_argument("--remote-device", required=True, help="line-in/loopback input device index/name")
    p.add_argument("--sample-rate", type=int, default=16000,
                   help="PortAudio capture rate; resampled to 16 kHz for models")
    p.add_argument("--block-seconds", type=float, default=0.2)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9090)
    p.add_argument("--language", default="ru")
    p.add_argument("--asr-model", default="small")
    p.add_argument("--dus-model", default=DEFAULT_DUSHA)
    p.add_argument("--dus-device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--emotion-window", type=float, default=4.0)
    p.add_argument("--emotion-hop", type=float, default=2.0)
    p.add_argument("--queue-blocks", type=int, default=50)
    args = p.parse_args()

    print("Loading DUSHA emotion model (once)...", flush=True)
    emotion_model = EmotionModel(args.dus_model, args.dus_device)
    stop = threading.Event()
    streams = []
    workers = []
    try:
        # Both InputStreams are opened simultaneously; if the host API/device
        # cannot support this combination, sounddevice will raise an exception.
        for label, device in (("MIC", args.mic_device), ("REMOTE", args.remote_device)):
            stream, threads = run_channel(label, device, args, emotion_model, stop)
            streams.append(stream)
            workers.extend(threads)
        for stream in streams:
            stream.start()
        print("Running. Ctrl+C to stop.", flush=True)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        stop.set()
        for stream in streams:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        for thread in workers:
            thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
