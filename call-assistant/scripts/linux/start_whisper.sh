#!/usr/bin/env bash
# Сервер распознавания речи (WhisperLive). Не закрывать, пока идёт работа.
# Запуск: ./scripts/linux/start_whisper.sh
set -euo pipefail

# ======================= НАСТРОЙКИ =======================
# Папка WhisperLive (git clone https://github.com/collabora/WhisperLive), у неё своё окружение .venv.
WHISPERLIVE="$HOME/Seti/WhisperLive"

# Модель (папка CTranslate2).
#   "$HOME/Seti/whisper-small"     — стандартная Small: тянет двоих собеседников даже на 6 ГБ видеопамяти
#   "$HOME/Seti/whisper-ft/model"  — дообученная Large: точнее, но на слабой видеокарте на двоих
#                                    не успевает (выкидывает куски по 30 с); на новом ноутбуке успевает
#   "<папка дообученной Small>"    — когда появится (дистилляция из Large)
MODEL="$HOME/Seti/whisper-small"

# Отдельная копия модели на каждого собеседника (флаг -nsm).
#   1 — каждому своя копия: быстрее, больше видеопамяти (рабочий режим для двух Small)
#   0 — одна копия на всех, по очереди: меньше памяти, медленнее
SEPARATE_MODELS=1

# Порт. Если меняете — поменяйте WHISPER_PORT в start_run.sh / start_all.sh и WHISPER в start_hints.sh.
PORT=9090

# Сколько клиентов одновременно. На один звонок нужно 2 (оператор + клиент).
MAX_CLIENTS=4

# Движок распознавания.
#   "faster_whisper"        — наш (CUDA или процессор)
#   "openvino", "tensorrt"  — есть в WhisperLive, у нас не настроены
BACKEND="faster_whisper"
# =========================================================

cd "$WHISPERLIVE"
# Библиотеки видеокарты (cuBLAS, cuDNN) из окружения WhisperLive.
# Без этого: "Library libcublas.so.12 is not found or cannot be loaded".
SP="$(echo "$WHISPERLIVE"/.venv/lib/python3*/site-packages/nvidia)"
export LD_LIBRARY_PATH="$SP/cublas/lib:$SP/cudnn/lib:${LD_LIBRARY_PATH:-}"

args=(run_server.py --port "$PORT" --backend "$BACKEND" --max_clients "$MAX_CLIENTS" -fw "$MODEL")
[[ "$SEPARATE_MODELS" == 1 ]] && args+=(-nsm)

echo "WhisperLive: модель $MODEL, порт $PORT"
exec "$WHISPERLIVE/.venv/bin/python" "${args[@]}"
