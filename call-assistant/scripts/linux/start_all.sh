#!/usr/bin/env bash
# Запускает всё сразу: сервер подсказок и сервер распознавания в фоне (их вывод — в logs/run/),
# ждёт, пока оба ответят, открывает главную в браузере и запускает прогон в этом терминале.
# Ctrl+C останавливает прогон и оба сервера.
# Настройки каждой части — в начале её скрипта (start_hints / start_whisper / start_run).
set -uo pipefail

# ======================= НАСТРОЙКИ =======================
HINTS_PORT=8000     # должен совпадать с PORT в start_hints.sh
WHISPER_PORT=9090   # должен совпадать с PORT в start_whisper.sh
OPEN_BROWSER=1      # 0 — не открывать браузер
RUN=1               # 0 — только поднять серверы, прогон запустить потом вручную (start_run.sh)
WAIT_SECONDS=180    # сколько ждать серверы (загрузка модели может занять минуту-две)
# =========================================================

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$ROOT/logs/run"

pids=()
cleanup() { echo; echo "Останавливаю серверы..."; kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT INT TERM

"$HERE/start_hints.sh"   > "$ROOT/logs/run/hints.log"   2>&1 & pids+=($!)
"$HERE/start_whisper.sh" > "$ROOT/logs/run/whisper.log" 2>&1 & pids+=($!)

wait_port() {  # порт, название, лог
  for ((i = 0; i < WAIT_SECONDS; i += 2)); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; then echo "$2 готов"; return 0; fi
    sleep 2
  done
  echo "$2 не ответил за $WAIT_SECONDS с — смотрите $3" >&2; return 1
}

wait_port "$HINTS_PORT" "Сервер подсказок" "logs/run/hints.log";     ok1=$?
wait_port "$WHISPER_PORT" "Распознавание речи" "logs/run/whisper.log"; ok2=$?

[[ "$OPEN_BROWSER" == 1 && $ok1 == 0 ]] && (xdg-open "http://127.0.0.1:$HINTS_PORT/" >/dev/null 2>&1 &)
if [[ "$RUN" == 1 && $ok1 == 0 && $ok2 == 0 ]]; then
  sleep 3   # дать WhisperLive догрузить модель после открытия порта
  "$HERE/start_run.sh"
  echo "Прогон закончен. Серверы работают, Ctrl+C — остановить."
fi
wait
