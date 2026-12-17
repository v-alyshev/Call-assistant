# Прогон звонка: запись из папки audio или живой звук -> текст + PAD -> сервер подсказок.
# Перед запуском должны работать сервер подсказок и сервер распознавания речи.
# Запуск: двойной щелчок по start_run.bat или в PowerShell: .\start_run.ps1

# ======================= НАСТРОЙКИ =======================
$ROOT = (Resolve-Path "$PSScriptRoot\..\..").Path

# Python клиента (torch, transformers, whisper-live, sounddevice).
#   "$ROOT\client\.venv\Scripts\python.exe"                   — окружение внутри проекта
#   "C:\Seti\whisperlive_dual_test\.venv\Scripts\python.exe"  — старое окружение примера преподавателя
$PYTHON = "$ROOT\client\.venv\Scripts\python.exe"

# Режим.
#   "wav"  — прогнать две записи из папки audio (оператор и клиент отдельными файлами)
#   "live" — живой звонок: звук с двух устройств (микрофон оператора и звук клиента)
$MODE = "wav"

# --- для "wav": файлы в папке audio (один канал = один собеседник)
$MIC_WAV    = "$ROOT\audio\operator.wav"
$REMOTE_WAV = "$ROOT\audio\client.wav"

# --- для "live": номера устройств из списка `python -m sounddevice` (берите строки MME)
#   Оператор — его микрофон/гарнитура. Клиент — «Стерео микшер» или «CABLE Output (VB-Audio)».
$MIC_DEVICE    = 1
$REMOTE_DEVICE = 3
#   Частота устройств: 48000 (обычно), 44100 (если "Invalid sample rate"), 16000
$SAMPLE_RATE = 48000

# Язык распознавания: "ru"; "en" и другие коды Whisper
$LANGUAGE = "ru"

# Где сервер распознавания речи
$WHISPER_HOST = "127.0.0.1"
$WHISPER_PORT = 9090

# Где сервер подсказок
$SERVER = "http://127.0.0.1:8000"

# Имя звонка (под ним он будет на экране и в логах).
#   ""        — по дате и времени, например call-20261217-101500
#   "test1"   — своё имя (лог перезапишется, если имя повторится)
$CALL_ID = ""

# Устройство для модели эмоций WavLM.
#   ""     — видеокарта, если есть
#   "cpu"  — процессор (если не хватает видеопамяти: "CUDA out of memory")
$DUS_DEVICE = ""

# Дополнительные флаги клиента (через пробел), например:
#   "--print-windows"      — печатать PAD каждого окна эмоций (4 с)
#   "--min-confidence 0.3" — строже отсекать тишину и шум (по умолчанию 0.2)
#   "--pad-top-n 2"        — PAD только по двум самым вероятным эмоциям
#   "--show-partial"       — печатать недоговорённые куски фраз
$EXTRA = ""
# =========================================================
if (-not (Test-Path $PYTHON)) { Write-Host "Нет Python: $PYTHON`nСоздайте окружение (README, «Установка»): cd $ROOT\client; uv venv .venv; uv pip install --python .venv -r requirements.txt" -ForegroundColor Red; exit 1 }

if ($CALL_ID -eq "") { $CALL_ID = "call-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
$env:PYTHONUTF8 = "1"
$answers = "$ROOT\logs\answers\$CALL_ID.jsonl"
New-Item -ItemType Directory -Force "$ROOT\logs\answers" | Out-Null

$common = "--host $WHISPER_HOST --port $WHISPER_PORT --language $LANGUAGE"
if ($DUS_DEVICE -ne "") { $common += " --dus-device $DUS_DEVICE" }
if ($EXTRA -ne "") { $common += " $EXTRA" }

if ($MODE -eq "wav") {
    foreach ($f in @($MIC_WAV, $REMOTE_WAV)) { if (-not (Test-Path $f)) { Write-Host "Нет файла: $f" -ForegroundColor Red; exit 1 } }
    $client = "`"$PYTHON`" `"$ROOT\client\dual_wav_pad.py`" --mic `"$MIC_WAV`" --remote `"$REMOTE_WAV`" $common"
} elseif ($MODE -eq "live") {
    $client = "`"$PYTHON`" `"$ROOT\client\dual_live_pad.py`" --mic-device $MIC_DEVICE --remote-device $REMOTE_DEVICE --sample-rate $SAMPLE_RATE $common"
} else {
    Write-Host "MODE должен быть wav или live" -ForegroundColor Red; exit 1
}
$bridge = "`"$PYTHON`" `"$ROOT\client\to_server.py`" --server $SERVER --call $CALL_ID --log `"$answers`""

$Host.UI.RawUI.WindowTitle = "Прогон $CALL_ID ($MODE)"
Write-Host "Звонок $CALL_ID, режим $MODE. Экран: $SERVER/ui" -ForegroundColor Cyan
# cmd /c — чтобы русские буквы не портились при передаче между программами
cmd /c "$client | $bridge"
