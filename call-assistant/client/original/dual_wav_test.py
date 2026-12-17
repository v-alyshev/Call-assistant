#!/usr/bin/env python3
"""Run WhisperLive ASR and WavLM-DUSHA emotion classification in parallel
for two independent mono WAV channels (MIC and REMOTE).
"""
from __future__ import annotations
import argparse, queue, threading, time
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from whisper_live.client import StreamingTranscriptionClient

SR = 16000
DUSHA_MODEL = "xbgoose/wavlm-base-speech-emotion-recognition-russian-dusha-finetuned"

def load_pcm(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr), SR)
        audio = resample_poly(audio, SR // g, int(sr) // g)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)

class EmotionRunner:
    """One loaded WavLM model; serializes inference if both channel workers share it."""
    def __init__(self, model_name, device):
        self.device = torch.device(device)
        self.extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")
        self.model = AutoModelForAudioClassification.from_pretrained(model_name).to(self.device).eval()
        self.lock = threading.Lock()
        self.labels = self.model.config.id2label

    def predict(self, waveform):
        inputs = self.extractor(waveform.astype(np.float32), sampling_rate=SR,
                                return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.lock, torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        order = np.argsort(probs)[::-1]
        return [(self.labels.get(int(i), str(i)), float(probs[i])) for i in order]

def emotion_worker(label, q, runner, win_sec, hop_sec, stop_event):
    """Sliding-window SER; classify 4s windows every 2s by default."""
    win = int(win_sec * SR)
    hop = int(hop_sec * SR)
    ring = np.empty(0, dtype=np.float32)
    next_at = win
    consumed = 0
    while not stop_event.is_set() or not q.empty():
        try:
            chunk = q.get(timeout=0.2)
        except queue.Empty:
            continue
        x = chunk.astype(np.float32) / 32768.0
        ring = np.concatenate((ring, x))
        consumed += len(x)
        # Bound memory to a little more than the active analysis window.
        if len(ring) > win + hop:
            ring = ring[-(win + hop):]
        if consumed >= next_at and len(ring) >= min(win, int(2.0*SR)):
            frame = ring[-win:] if len(ring) >= win else ring
            start = max(0.0, (consumed-len(frame))/SR)
            end = consumed/SR
            try:
                pred = runner.predict(frame)
                top = ", ".join(f"{name}={score:.2f}" for name,score in pred[:3])
                print(f"[{label}][EMOTION {start:.1f}-{end:.1f}s] {top}", flush=True)
            except Exception as e:
                print(f"[{label}][DUSHA ERROR] {e!r}", flush=True)
            next_at += hop

def asr_worker(label, audio, args, emotion_q, errors):
    def partial(text, segments):
        print(f"[{label}][ASR partial] {text}", flush=True)
    def committed(text, segments):
        print(f"[{label}][ASR final] {text}", flush=True)
    client = StreamingTranscriptionClient(
        args.host, args.port, lang=args.language, model=args.asr_model,
        on_partial_transcript=partial, on_committed_transcript=committed,
        on_error=lambda e: (print(f"[{label}][ASR ERROR] {e!r}", flush=True),
                            errors.append((label, repr(e)))),
    )
    chunk_samples = max(1, int(SR * args.chunk_seconds))
    try:
        with client:
            for i in range(0, len(audio), chunk_samples):
                chunk = audio[i:i+chunk_samples]
                client.send(chunk.tobytes(), pcm_format="int16")
                # Non-blocking enqueue: do not let SER slow down live ASR.
                try: emotion_q.put_nowait(chunk.copy())
                except queue.Full:
                    print(f"[{label}] DUSHA queue full; emotion block dropped", flush=True)
                time.sleep(len(chunk)/SR)
    except Exception as e:
        errors.append((label, repr(e)))
        print(f"[{label}][ASR ERROR] {e!r}", flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mic", required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--language", default="ru")
    ap.add_argument("--asr-model", default="small")
    ap.add_argument("--chunk-seconds", type=float, default=1.0)
    ap.add_argument("--dus-model", default=DUSHA_MODEL)
    ap.add_argument("--dus-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--emotion-window", type=float, default=4.0)
    ap.add_argument("--emotion-hop", type=float, default=2.0)
    ap.add_argument("--queue-size", type=int, default=40)
    args=ap.parse_args()

    print(f"Loading WavLM-DUSHA: {args.dus_model} on {args.dus_device}", flush=True)
    runner=EmotionRunner(args.dus_model,args.dus_device)
    errors=[]
    streams=[("MIC",args.mic),("REMOTE",args.remote)]
    jobs=[]
    for label,path in streams:
        audio=load_pcm(path)
        q=queue.Queue(maxsize=args.queue_size)
        stop=threading.Event()
        t_ser=threading.Thread(target=emotion_worker,
            args=(label,q,runner,args.emotion_window,args.emotion_hop,stop))
        t_asr=threading.Thread(target=asr_worker,args=(label,audio,args,q,errors))
        jobs.append((t_asr,t_ser,stop,q))
    for a,s,stop,q in jobs: s.start(); a.start()
    for a,s,stop,q in jobs:
        a.join(); stop.set(); s.join()
    if errors: print("Completed with errors:",errors)

if __name__=="__main__": main()
