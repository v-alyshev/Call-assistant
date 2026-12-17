#!/usr/bin/env bash
# Прогон звонка: записи из папки audio или живой звук -> текст + PAD -> сервер подсказок.
# Перед запуском должны работать сервер подсказок и сервер распознавания речи.
# Запуск: ./scripts/linux/start_run.sh
set -euo pipefail

# ======================= НАСТРОЙКИ =======================
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Python клиента (torch, transformers, whisper-live, sounddevice).
#   "$ROOT/client/.venv/bin/python"                    — окружение внутри проекта
#   "$HOME/Seti/whisperlive_dual_test/.venv/bin/python" — старое окружение примера преподавателя
PYTHON="$ROOT/client/.venv/bin/python"

# Режим.
#   "wav"  — прогнать две записи из папки audio (оператор и клиент отдельными файлами)
#   "live" — живой звонок: звук с двух устройств (микрофон оператора и звук клиента)
MODE="wav"

# --- для "wav": файлы в папке audio (один канал = один собеседник)
MIC_WAV="$ROOT/audio/operator.wav"
REMOTE_WAV="$ROOT/audio/client.wav"

# --- для "live": номера или имена устройств из `python -m sounddevice`
#   Оператор — микрофон/гарнитура. Клиент — монитор звука созвона (pulse/pipewire monitor) или ALSA-устройство из ~/.asoundrc.
MIC_DEVICE=1
REMOTE_DEVICE=3
#   Частота устройств: 48000 (обычно), 44100 (если "Invalid sample rate"), 16000
SAMPLE_RATE=48000

# Язык распознавания: "ru"; "en" и другие коды Whisper
LANGUAGE="ru"

# Где сервер распознавания речи
WHISPER_HOST="127.0.0.1"
WHISPER_PORT=9090

# Где сервер подсказок
SERVER="http://127.0.0.1:8000"

# Имя звонка (под ним он будет на экране и в логах).
#   ""       — по дате и времени, например call-20261217-101500
#   "test1"  — своё имя (лог перезапишется, если имя повторится)
CALL_ID=""

# Устройство для модели эмоций WavLM.
#   ""     — видеокарта, если есть
#   "cpu"  — процессор (если не хватает видеопамяти: "CUDA out of memory")
DUS_DEVICE=""

# Дополнительные флаги клиента (через пробел), например:
#   "--print-windows"      — печатать PAD каждого окна эмоций (4 с)
#   "--min-confidence 0.3" — строже отсекать тишину и шум (по умолчанию 0.2)
#   "--pad-top-n 2"        — PAD только по двум самым вероятным эмоциям
#   "--show-partial"       — печатать недоговорённые куски фраз
# Просодия включена в ветке feature/prosody; EXTRA="" — контрольный прогон.
EXTRA="--prosody"
# =========================================================

[[ -z "$CALL_ID" ]] && CALL_ID="call-$(date +%Y%m%d-%H%M%S)"
export PYTHONUTF8=1
mkdir -p "$ROOT/logs/answers"
ANSWERS="$ROOT/logs/answers/$CALL_ID.jsonl"

common=(--host "$WHISPER_HOST" --port "$WHISPER_PORT" --language "$LANGUAGE")
[[ -n "$DUS_DEVICE" ]] && common+=(--dus-device "$DUS_DEVICE")
# shellcheck disable=SC2206
[[ -n "$EXTRA" ]] && common+=($EXTRA)

if [[ "$MODE" == wav ]]; then
  for f in "$MIC_WAV" "$REMOTE_WAV"; do [[ -f "$f" ]] || { echo "Нет файла: $f" >&2; exit 1; }; done
  client=("$PYTHON" "$ROOT/client/dual_wav_pad.py" --mic "$MIC_WAV" --remote "$REMOTE_WAV" "${common[@]}")
elif [[ "$MODE" == live ]]; then
  client=("$PYTHON" "$ROOT/client/dual_live_pad.py" --mic-device "$MIC_DEVICE" --remote-device "$REMOTE_DEVICE" --sample-rate "$SAMPLE_RATE" "${common[@]}")
else
  echo "MODE должен быть wav или live" >&2; exit 1
fi

echo "Звонок $CALL_ID, режим $MODE. Экран: $SERVER/ui"
"${client[@]}" | "$PYTHON" "$ROOT/client/to_server.py" --server "$SERVER" --call "$CALL_ID" --log "$ANSWERS"
