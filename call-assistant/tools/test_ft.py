import sys, time
from faster_whisper import WhisperModel

model_dir, wav = sys.argv[1], sys.argv[2]
ctype = sys.argv[3] if len(sys.argv) > 3 else "int8_float16"

t = time.time()
model = WhisperModel(model_dir, device="cuda", compute_type=ctype)
print(f"загрузка: {time.time()-t:.1f} с ({ctype})")

t = time.time()
segments, info = model.transcribe(wav, language="ru", beam_size=1, vad_filter=True, condition_on_previous_text=False)
for s in segments:
    print(f"[{s.start:6.2f} – {s.end:6.2f}] {s.text}")
print(f"распознавание: {time.time()-t:.1f} с, длина аудио {info.duration:.1f} с")