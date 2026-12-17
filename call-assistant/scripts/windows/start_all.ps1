# Запускает всё сразу: сервер подсказок и сервер распознавания в отдельных окнах,
# ждёт, пока оба ответят, открывает главную в браузере и запускает прогон в этом окне.
# Настройки каждой части — в начале её скрипта (start_hints / start_whisper / start_run).

# ======================= НАСТРОЙКИ =======================
$HINTS_PORT   = 8000    # должен совпадать с $PORT в start_hints.ps1
$WHISPER_PORT = 9090    # должен совпадать с $PORT в start_whisper.ps1
$OPEN_BROWSER = $true   # $false — не открывать браузер
$RUN          = $true   # $false — только поднять серверы, прогон запустить потом вручную (start_run)
$WAIT_SECONDS = 180     # сколько ждать серверы (загрузка модели может занять минуту-две)
# =========================================================

function Wait-Port($port, $name) {
    $t0 = Get-Date
    while (((Get-Date) - $t0).TotalSeconds -lt $WAIT_SECONDS) {
        try { $c = New-Object Net.Sockets.TcpClient; $c.Connect("127.0.0.1", $port); $c.Close(); Write-Host "$name готов" -ForegroundColor Green; return $true } catch { Start-Sleep 2 }
    }
    Write-Host "$name не ответил за $WAIT_SECONDS с — посмотрите его окно" -ForegroundColor Red; return $false
}

$ps = "powershell.exe"
Start-Process $ps -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$PSScriptRoot\start_hints.ps1`""
Start-Process $ps -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$PSScriptRoot\start_whisper.ps1`""

$ok1 = Wait-Port $HINTS_PORT "Сервер подсказок"
$ok2 = Wait-Port $WHISPER_PORT "Распознавание речи"
if ($OPEN_BROWSER -and $ok1) { Start-Process "http://127.0.0.1:$HINTS_PORT/" }
if ($RUN -and $ok1 -and $ok2) {
    Start-Sleep 3   # дать WhisperLive догрузить модель после открытия порта
    & "$PSScriptRoot\start_run.ps1"
}
