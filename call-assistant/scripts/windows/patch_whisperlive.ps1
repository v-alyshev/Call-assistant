# Один раз после git clone WhisperLive: на видеокарте брать int8_float16 вместо float16.
# Нужно для карт с 6–8 ГБ (RTX 2060): иначе Large не помещается, Small занимает вдвое больше памяти.
$WHISPERLIVE = "C:\Seti\WhisperLive"
$f = "$WHISPERLIVE\whisper_live\backend\faster_whisper_backend.py"
$t = Get-Content $f -Raw -Encoding UTF8
if ($t -match '"cuda", "int8_float16"') { Write-Host "Уже исправлено"; exit 0 }
$t = $t -replace '"cuda", "float16"', '"cuda", "int8_float16"'
[IO.File]::WriteAllText($f, $t, (New-Object Text.UTF8Encoding $false))
Write-Host "Готово: $f"
