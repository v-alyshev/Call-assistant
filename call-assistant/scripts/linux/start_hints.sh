#!/usr/bin/env bash
# Сервер подсказок (emr.py) + сайт: главная, экран оператора, логи.
# Запуск: ./scripts/linux/start_hints.sh
set -euo pipefail

# ======================= НАСТРОЙКИ =======================
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Python, в котором стоят fastapi, uvicorn, aiofiles.
#   "$ROOT/server/.venv/bin/python"       — окружение внутри проекта (см. README, «Установка»)
#   "$HOME/Seti/server/.venv/bin/python"  — старое окружение, если проект ещё не переносили
PYTHON="$ROOT/server/.venv/bin/python"

# Порт сайта.
#   8000 — обычный;  8010 (или любой свободный) — если 8000 занят ("address already in use")
#   Если меняете, поменяйте и SERVER в start_run.sh и HINTS_PORT в start_all.sh.
PORT=8000

# С каких адресов пускать.
#   "127.0.0.1" — только с этого компьютера
#   "0.0.0.0"   — со всей локальной сети (экран можно открыть с другого ПК: http://<IP>:8000/ui)
LISTEN="127.0.0.1"

# Где искать сервер распознавания речи (только чтобы показать на главной, работает ли он).
#   "127.0.0.1:9090" — на этом же ПК;  "192.168.1.20:9090" — на другой машине
WHISPER="127.0.0.1:9090"

# Куда писать итоговые логи звонков.
LOGS="$ROOT/logs/calls"

# Печатать каждый запрос от страниц ("GET /api/... 200 OK").
#   0 — не печатать (обычно);  1 — для отладки
ACCESS_LOG=0
# =========================================================

args=("$ROOT/server/emr.py" --host "$LISTEN" --port "$PORT" --whisper "$WHISPER" --logs "$LOGS")
[[ "$ACCESS_LOG" == 1 ]] && args+=(--access-log)

echo "Сервер подсказок: http://127.0.0.1:$PORT/"
exec "$PYTHON" "${args[@]}"
