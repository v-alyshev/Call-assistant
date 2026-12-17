# Сервер распознавания речи (WhisperLive). Окно не закрывать, пока идёт работа.
# Запуск: двойной щелчок по start_whisper.bat или в PowerShell: .\start_whisper.ps1

# ======================= НАСТРОЙКИ =======================
# Папка WhisperLive (git clone https://github.com/collabora/WhisperLive), у неё своё окружение .venv.
$WHISPERLIVE = "C:\Seti\WhisperLive"

# Модель (папка CTranslate2, путь без русских букв).
#   "C:\Seti\whisper-small"     — стандартная Small. Работает на RTX 2060 (6 ГБ) на двоих собеседников.
#   "C:\Seti\whisper-ft\model"  — дообученная Large. Точнее, но на RTX 2060 на двоих не успевает
#                                 (выкидывает куски по 30 с). Годится для одного потока или мощной видеокарты.
#   "<папка дообученной Small>" — когда появится (дистилляция из Large).
$MODEL = "C:\Seti\whisper-small"

# Отдельная копия модели на каждого собеседника (флаг -nsm).
#   $true  — каждому своя копия: быстрее, больше видеопамяти (наш рабочий режим для двух Small)
#   $false — одна копия на всех, собеседники по очереди: меньше памяти, медленнее
$SEPARATE_MODELS = $true

# Порт. Если меняете — поменяйте $WHISPER_PORT в start_run.ps1 и $WHISPER в start_hints.ps1.
$PORT = 9090

# Сколько клиентов одновременно. На один звонок нужно 2 (оператор + клиент).
$MAX_CLIENTS = 4

# Движок распознавания.
#   "faster_whisper" — наш (CUDA или процессор)
#   "openvino", "tensorrt" — есть в WhisperLive, у нас не настроены
$BACKEND = "faster_whisper"
# =========================================================

Set-Location $WHISPERLIVE
# Библиотеки видеокарты (cuBLAS, cuDNN) из окружения WhisperLive. Без этого: "cublas64_12.dll is not found".
$SP = "$WHISPERLIVE\.venv\Lib\site-packages\nvidia"
$env:PATH = "$SP\cublas\bin;$SP\cudnn\bin;" + $env:PATH

$args_ = @("run_server.py", "--port", $PORT, "--backend", $BACKEND, "--max_clients", $MAX_CLIENTS, "-fw", $MODEL)
if ($SEPARATE_MODELS) { $args_ += "-nsm" }

$Host.UI.RawUI.WindowTitle = "Распознавание речи :$PORT"
Write-Host "WhisperLive: модель $MODEL, порт $PORT" -ForegroundColor Cyan
& "$WHISPERLIVE\.venv\Scripts\python.exe" @args_
