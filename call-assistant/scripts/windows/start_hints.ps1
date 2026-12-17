# Сервер подсказок (emr.py) + сайт: главная, экран оператора, логи.
# Запуск: двойной щелчок по start_hints.bat или в PowerShell: .\start_hints.ps1

# ======================= НАСТРОЙКИ =======================
$ROOT = (Resolve-Path "$PSScriptRoot\..\..").Path

# Python, в котором стоят fastapi, uvicorn, aiofiles.
#   "$ROOT\server\.venv\Scripts\python.exe"   — окружение внутри проекта (см. README, «Установка»)
#   "C:\Seti\server\.venv\Scripts\python.exe" — старое окружение, если проект ещё не переносили
$PYTHON = "$ROOT\server\.venv\Scripts\python.exe"

# Порт сайта.
#   8000 — обычный;  8010 (или любой свободный) — если 8000 занят ("only one usage of each socket address")
#   Если меняете, поменяйте и $SERVER в start_run.ps1.
$PORT = 8000

# С каких адресов пускать.
#   "127.0.0.1" — только с этого компьютера
#   "0.0.0.0"   — со всей локальной сети (экран оператора можно открыть с другого ПК: http://<IP этого ПК>:8000/ui)
$LISTEN = "127.0.0.1"

# Где искать сервер распознавания речи (только чтобы показать на главной, работает ли он).
#   "127.0.0.1:9090" — на этом же ПК;  "192.168.1.20:9090" — на другой машине
$WHISPER = "127.0.0.1:9090"

# Куда писать итоговые логи звонков.
$LOGS = "$ROOT\logs\calls"

# Печатать в окне каждый запрос от страниц ("GET /api/... 200 OK").
#   $false — не печатать (обычно);  $true — для отладки
$ACCESS_LOG = $false
# =========================================================
if (-not (Test-Path $PYTHON)) { Write-Host "Нет Python: $PYTHON`nСоздайте окружение (README, «Установка»): cd $ROOT\server; uv venv .venv; uv pip install --python .venv -r requirements.txt" -ForegroundColor Red; exit 1 }

$args_ = @("$ROOT\server\emr.py", "--host", $LISTEN, "--port", $PORT, "--whisper", $WHISPER, "--logs", $LOGS)
if ($ACCESS_LOG) { $args_ += "--access-log" }

$Host.UI.RawUI.WindowTitle = "Сервер подсказок :$PORT"
Write-Host "Сервер подсказок: http://127.0.0.1:$PORT/" -ForegroundColor Cyan
& $PYTHON @args_
