import sys
from faster_whisper import WhisperModel
m = WhisperModel("model", device="cuda", compute_type="int8_float16")
opts = {
    "как было":           dict(vad_filter=True),
    "окна по 10 с":       dict(vad_filter=True, chunk_length=10),
    "без фильтра тишины": dict(vad_filter=False),
    "без опоры на прошлое": dict(vad_filter=True, condition_on_previous_text=False),
}
for name, o in opts.items():
    print(f"\n=== {name}")
    segs, _ = m.transcribe(sys.argv[1], language="ru", beam_size=1, clip_timestamps="85,145", **o)
    for s in segs:
        print(f"[{s.start:6.2f} – {s.end:6.2f}] {s.text}")