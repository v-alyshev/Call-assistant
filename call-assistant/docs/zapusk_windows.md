# Всё то же самое под Windows (10/11, видеокарта NVIDIA)

Это аналог четырёх Linux-инструкций в одном файле:
- `test_whisper_finetuned.md` (тест дообученной модели) → шаги 1–4;
- `zapusk_prototip_large_noutbuk.md` и `zapusk_dual_test_arch.md` (сервер + пример преподавателя, живой режим) → шаги 5–9;
- `zapusk_fraza_pad.md` (фраза + PAD) → шаг 10.

## Что скачать и откуда (заранее ничего не нужно)

| Что | Откуда | Как | Шаг |
|---|---|---|---|
| Git, uv, FFmpeg | интернет | `winget install ...` | 1 |
| Python 3.12 | интернет | `uv` скачает сам | 2 |
| Дообученная модель Whisper (~3,1 ГБ) | Яндекс.Диск, папка `whisper-ctranslate` | блок команд PowerShell или браузер | 3 |
| Сервер WhisperLive | GitHub | `git clone https://github.com/collabora/WhisperLive.git` | 5 |
| Пример преподавателя `dual_test.zip` | файлы проекта (Library → `dual_test/dual_test.zip`) | скачать в браузере в `C:\Seti` | 6 |
| Файлы «фраза + PAD» `dual_test_pad.zip` | файлы проекта (Library → `dual_test/pad/dual_test_pad.zip`) | скачать в браузере в `C:\Seti` | 10 |
| VB-Cable (если нет «Стерео микшера») | vb-audio.com, раздел VB-CABLE | скачать и установить | 9 |
| Python-библиотеки (torch, faster-whisper и т. д.) | интернет | ставятся командами `uv pip install` | 2, 5, 6 |
| Модель эмоций DUSHA (~378 МБ) | Hugging Face | скачается сама при первом запуске | 8 |

Через git клонируется только WhisperLive. Остальное — архивы или скачивается само. Всего около 10–12 ГБ (большую часть занимают библиотеки видеокарты и torch).

Будут три папки рядом в `C:\Seti`:
- `C:\Seti\whisper-ft` — дообученная модель и тест;
- `C:\Seti\WhisperLive` — сервер распознавания речи;
- `C:\Seti\whisperlive_dual_test` — пример преподавателя (два входа: оператор и клиент, плюс эмоции);
- у каждой своё окружение `.venv`.

Все команды вводятся в **PowerShell** (Пуск → «PowerShell»). Python всегда запускаем по полному пути `.venv\Scripts\python.exe`, тогда не нужно «включать» окружение.

Главные отличия от Linux:
- вместо `pacman` программы ставятся через `winget` (есть в Windows 10/11);
- вместо `LD_LIBRARY_PATH` библиотеки видеокарты подключаются через переменную `PATH` (одна строка перед запуском сервера);
- вместо `sed` правки делаются командой PowerShell (готовые строки ниже);
- вместо `~/.asoundrc` звуковые устройства выбираются по номеру из списка, а звук собеседника берётся через «Стерео микшер» или виртуальный кабель VB-Cable.

---

## Шаг 1. Драйвер и программы (один раз)

1. Драйвер NVIDIA: обычно уже стоит. Проверка:
   ```powershell
   nvidia-smi
   ```
   Должна показаться видеокарта и объём памяти (строка `MiB`). Запомните объём. Если команды нет, поставьте драйвер с сайта NVIDIA (или через приложение NVIDIA) и перезагрузитесь.
   Отдельно ставить CUDA Toolkit **не нужно**: нужные библиотеки поставятся в окружение.

2. Программы:
   ```powershell
   winget install --id Git.Git -e
   winget install --id astral-sh.uv -e
   winget install --id Gyan.FFmpeg -e
   ```
   После этого **закройте и откройте PowerShell заново**, чтобы команды `git`, `uv`, `ffmpeg` стали видны. Проверка:
   ```powershell
   git --version; uv --version; ffmpeg -version
   ```
   Python отдельно ставить не нужно: `uv` сам скачает Python 3.12.

---

## Шаг 2. Окружение для теста модели (один раз)

```powershell
mkdir C:\Seti\whisper-ft\model -Force
cd C:\Seti\whisper-ft
uv venv -p 3.12 .venv
uv pip install --python .venv\Scripts\python.exe faster-whisper "av<19" nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
.venv\Scripts\python.exe -c "import faster_whisper, ctranslate2; print('ok', ctranslate2.get_cuda_device_count())"
```
Должно напечатать `ok 1`. Если `ok 0`, драйвер не видит видеокарту (вернитесь к шагу 1).

`av<19` обязательно: в версии 19 убрали параметр, который нужен faster-whisper (ошибка `metadata_errors`).

## Шаг 3. Скачать модель (~3,1 ГБ, только нужная папка)

Нужна только папка `whisper-ctranslate`. Папку `whisper-finetuned-manual` (6,2 ГБ) не качаем.
```powershell
cd C:\Seti\whisper-ft\model
$KEY = "https://disk.yandex.ru/d/DS8tRWFREPrfIA"
$files = "config.json","model.bin","preprocessor_config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","vocabulary.json"
foreach ($f in $files) {
  $api = "https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key=" + [uri]::EscapeDataString($KEY) + "&path=" + [uri]::EscapeDataString("/whisper-ctranslate/$f")
  $url = (Invoke-RestMethod $api).href
  curl.exe -L -C - -o $f $url
}
dir
```
`model.bin` должен весить около 3,1 ГБ. Если скачивание оборвалось, запустите тот же блок ещё раз: файл докачается.
(Можно и через браузер: открыть ссылку, зайти в `whisper-ctranslate`, скачать все файлы в `C:\Seti\whisper-ft\model`.)

## Шаг 4. Тест модели

Создайте файл `C:\Seti\whisper-ft\test_ft.py` (Блокнот → «Сохранить как», кодировка UTF-8, тип «Все файлы»):
```python
import sys, time
from faster_whisper import WhisperModel

model_dir, wav = sys.argv[1], sys.argv[2]
ctype = sys.argv[3] if len(sys.argv) > 3 else "int8_float16"

t = time.time()
model = WhisperModel(model_dir, device="cuda", compute_type=ctype)
print(f"загрузка: {time.time()-t:.1f} с ({ctype})")

t = time.time()
segments, info = model.transcribe(wav, language="ru", beam_size=1, vad_filter=True,
                                  condition_on_previous_text=False)
for s in segments:
    print(f"[{s.start:6.2f} – {s.end:6.2f}] {s.text}")
print(f"распознавание: {time.time()-t:.1f} с, длина аудио {info.duration:.1f} с")
```

Подготовьте русскую запись (например, из приложения «Звукозапись») и запустите:
```powershell
cd C:\Seti\whisper-ft
ffmpeg -i запись.m4a -ac 1 -ar 16000 test.wav
$SP = "$PWD\.venv\Lib\site-packages\nvidia"
$env:PATH = "$SP\cublas\bin;$SP\cudnn\bin;" + $env:PATH
.venv\Scripts\python.exe test_ft.py model test.wav int8_float16
```
`condition_on_previous_text=False` обязательно: без него дообученная модель на длинных записях пропускает куски речи по 15–40 секунд (проверено 2026-12-17). Окна короче 30 секунд (`chunk_length=10`) не нужны: они рвут слова на стыках.

Строки с `$SP` и `$env:PATH` — это замена `LD_LIBRARY_PATH`: они говорят Windows, где лежат библиотеки видеокарты. Действуют только в этом окне PowerShell, поэтому вводятся в каждом новом окне перед запуском.

Режим по объёму видеопамяти (из `nvidia-smi`):
| Видеопамять | Последний параметр | Примерно занимает |
|---|---|---|
| 8 ГБ и больше | `float16` | ~4,5 ГБ |
| 4–6 ГБ | `int8_float16` (по умолчанию) | ~2,5–3 ГБ |
| меньше 4 ГБ | `int8` | чуть меньше |

---

## Шаг 5. Сервер WhisperLive (один раз)

```powershell
cd C:\Seti
git clone https://github.com/collabora/WhisperLive.git
cd C:\Seti\WhisperLive
uv venv -p 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements\server.txt
uv pip install --python .venv\Scripts\python.exe nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
.venv\Scripts\python.exe -c "import fastapi, faster_whisper, av; print('ok', av.__version__)"
```
Должно напечатать `ok 18...` (версия ниже 19 ставится сама).

Если видеопамяти меньше 8 ГБ: сервер сам включает `float16` (Large ~4,5 ГБ + ~1 ГБ на эмоции). Переключите на `int8_float16`:
```powershell
cd C:\Seti\WhisperLive
$f = "whisper_live\backend\faster_whisper_backend.py"
(Get-Content $f -Raw -Encoding utf8).Replace('return "cuda", "float16"', 'return "cuda", "int8_float16"') | Set-Content $f -Encoding utf8 -NoNewline
Select-String int8_float16 $f
```
Должна найтись одна строка. Это правка в скачанном коде сервера, никуда не отправляется.

## Шаг 6. Пример преподавателя (один раз)

Скачайте `dual_test.zip` из файлов проекта (Library → `dual_test/dual_test.zip`) в `C:\Seti`, затем:
```powershell
cd C:\Seti
Expand-Archive dual_test.zip -DestinationPath . -Force
cd C:\Seti\whisperlive_dual_test
dir        # должны быть requirements.txt, dual_wav_test.py, dual_live.py
uv venv -p 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe git+https://github.com/collabora/WhisperLive.git
.venv\Scripts\python.exe -c "from whisper_live.client import StreamingTranscriptionClient; import torch; print('ok', torch.cuda.is_available())"
```
Должно напечатать `ok True`.

Важно: на Windows обычный `torch` из интернета — **без видеокарты**. Поэтому сначала ставим `torch` со специального адреса (`cu128`). Если видеокарты NVIDIA нет, вместо `cu128` пишите `cpu`.
Если напечаталось `ok False`, переставьте torch: `uv pip install --python .venv\Scripts\python.exe --reinstall torch --index-url https://download.pytorch.org/whl/cu128`.

Две правки кода (как на Linux, только командой PowerShell):

1. У модели DUSHA нет файла настроек подготовки звука, берём его у исходной модели `microsoft/wavlm-base`, а в `dual_live.py` заменяем `AutoProcessor` на `AutoFeatureExtractor`.
2. На Windows номера звуковых устройств передаются как текст, а программа ищет устройство по имени. Учим её понимать номер.

```powershell
cd C:\Seti\whisperlive_dual_test
function Fix($file, $from, $to) { (Get-Content $file -Raw -Encoding utf8).Replace($from, $to) | Set-Content $file -Encoding utf8 -NoNewline }
Fix dual_wav_test.py 'AutoFeatureExtractor.from_pretrained(model_name)' 'AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")'
Fix dual_live.py 'AutoProcessor.from_pretrained(model_id)' 'AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")'
Fix dual_live.py 'import AutoProcessor' 'import AutoFeatureExtractor'
Fix dual_live.py 'device=device,' 'device=int(device) if str(device).isdigit() else device,'
Select-String 'wavlm-base|isdigit' dual_wav_test.py, dual_live.py
```
Должны найтись 5 строк: по одной с названием модели DUSHA (в нём тоже есть `wavlm-base`) и с `microsoft/wavlm-base` в каждом файле, плюс строка с `isdigit` в `dual_live.py`. Проверка, что старое имя не осталось: `Select-String AutoProcessor dual_live.py` должна ничего не вывести.

## Шаг 7. Запуск сервера (окно PowerShell №1, каждый раз)

С дообученной моделью:
```powershell
cd C:\Seti\WhisperLive
$SP = "$PWD\.venv\Lib\site-packages\nvidia"
$env:PATH = "$SP\cublas\bin;$SP\cudnn\bin;" + $env:PATH
.venv\Scripts\python.exe run_server.py --port 9090 --backend faster_whisper --max_clients 4 -fw C:\Seti\whisper-ft\model
```
**Проверено 2026-12-17 на RTX 2060 (6 ГБ):** Large на двух собеседников не успевает (сервер выкидывает куски по 30 с, фразы начинаются ровно с 60,0 / 90,0). Рабочая схема — Small, у каждого собеседника своя копия (флаг `-nsm`):
```powershell
.venv\Scripts\python.exe run_server.py --port 9090 --backend faster_whisper --max_clients 4 -fw C:\Seti\whisper-small -nsm
```
Путь к стандартной Small выдаёт команда с `download_model('small')` ниже; папку лучше скопировать в `C:\Seti\whisper-small` (в пути не должно быть русских букв). Когда появится дообученная Small, подставьте её папку в `-fw`.

`-fw` = взять вашу модель вместо стандартной. Без `-fw` две одновременные загрузки модели падают с ошибкой `disabled_tqdm has no attribute _lock`, поэтому путь указываем всегда. Для стандартной `small` путь можно узнать так:
```powershell
.venv\Scripts\python.exe -c "from faster_whisper.utils import download_model; print(download_model('small'))"
```
Окно не закрывайте, сервер ждёт подключений. При первом запуске Windows может спросить про доступ к сети — разрешите для «Частных сетей».
В логе будет `Using Device=cuda with precision ...` — видно, какой режим включился.

## Шаг 8. Проверка на двух файлах (окно №2)

```powershell
cd C:\Seti\whisperlive_dual_test
ffmpeg -i запись1.m4a -ac 1 -ar 16000 operator.wav
ffmpeg -i запись2.m4a -ac 1 -ar 16000 client.wav
.venv\Scripts\python.exe dual_wav_test.py --mic operator.wav --remote client.wav --language ru
```
Первый запуск долгий: скачивается модель эмоций (~378 МБ). Потом пойдут строки `[MIC][ASR final] ...`, `[MIC][EMOTION 0.0-4.0s] ...`, `[REMOTE]...`.
`Connection closed normally (code 1000)` в конце — не ошибка: файлы закончились.

Сохранить готовые фразы в файл (на экране всё тоже будет видно):
```powershell
$env:PYTHONUTF8 = "1"; [Console]::OutputEncoding = [Text.Encoding]::UTF8
.venv\Scripts\python.exe dual_wav_test.py --mic operator.wav --remote client.wav --language ru | Tee-Object -FilePath vse.txt
Select-String "MIC\]\[ASR final" vse.txt | ForEach-Object Line | Set-Content operator_final.txt -Encoding utf8
Select-String "REMOTE\]\[ASR final" vse.txt | ForEach-Object Line | Set-Content client_final.txt -Encoding utf8
```
`vse.txt` — весь вывод, `operator_final.txt` и `client_final.txt` — только готовые фразы каждого. Первая строка нужна, чтобы не испортились русские буквы.

Расход видеопамяти в третьем окне: `nvidia-smi -l 1` (остановить: Ctrl+C).

Классы эмоций: 0 нейтрально, 1 злость, 2 радость, 3 грусть, 4 другое.

---

## Шаг 9. Живой режим: звук оператора и звук клиента

Нужны два входа:
- **оператор** — микрофон (обычный или гарнитуры);
- **клиент** — то, что звучит в наушниках/колонках (Дискорд, Zoom, телефон через компьютер).

На Linux второй вход давал «монитор» звуковой карты. На Windows есть два способа.

### Способ А. «Стерео микшер» (если он есть)
1. Win+R → `mmsys.cpl` → вкладка «Запись».
2. Правой кнопкой по пустому месту → «Показать отключённые устройства».
3. Если появился «Стерео микшер» (Stereo Mix) → правой кнопкой → «Включить».

Он записывает всё, что играет на встроенной звуковой карте. **Не работает**, если звук идёт в Bluetooth- или USB-наушники, и на многих новых ноутбуках его просто нет. Тогда способ Б.

### Способ Б. VB-Cable (бесплатный виртуальный кабель, работает всегда)
1. Скачайте с сайта vb-audio.com (раздел VB-CABLE), распакуйте, запустите `VBCABLE_Setup_x64.exe` от имени администратора, перезагрузитесь.
2. В программе созвона (Дискорд и т. п.) выберите **устройство вывода** «CABLE Input». Теперь звук собеседника попадает в кабель.
3. Чтобы самим слышать собеседника: `mmsys.cpl` → «Запись» → «CABLE Output» → «Свойства» → вкладка «Прослушать» → галочка «Прослушивать с данного устройства» → выбрать ваши наушники.
4. Микрофон в программе созвона оставьте обычный.

Bluetooth-гарнитура: микрофон гарнитуры в Windows называется «Головной телефон» / «Headset (… Hands-Free)». Как и на Linux, он работает только в режиме гарнитуры, программа созвона включает его сама.

### Найти номера устройств
```powershell
cd C:\Seti\whisperlive_dual_test
.venv\Scripts\python.exe -m sounddevice
```
Будет длинный список: одно и то же устройство повторяется несколько раз (MME, Windows DirectSound, Windows WASAPI, WDM-KS). Нужны строки с пометкой **MME** и с `(1 in, ...)` или больше входов. Запишите номер слева:
- микрофона (например `1 Микрофон (Realtek...), MME`);
- «Стерео микшер» или «CABLE Output» (например `3 CABLE Output (VB-Audio Virtual , MME`).

MME выбираем потому, что он сам подстраивает частоту звука, и два входа открываются одновременно без ошибок.

### Запуск
Окно №1 — сервер (шаг 7). Окно №2:
```powershell
cd C:\Seti\whisperlive_dual_test
.venv\Scripts\python.exe dual_live.py --mic-device 1 --remote-device 3 --sample-rate 48000
```
(подставьте свои номера). Остановить: Ctrl+C.

Если видеокарта не справляется: `--dus-device cpu`, `--emotion-hop 4`, или модель `small` на сервере.
Когда человек молчит, модель показывает «другое» около 0.99 — это нормально.

---

## Шаг 10. Фраза + PAD (вместо номеров эмоций)

Скачайте `dual_test/pad/dual_test_pad.zip` из файлов проекта в `C:\Seti`, затем:
```powershell
cd C:\Seti\whisperlive_dual_test
Expand-Archive C:\Seti\dual_test_pad.zip -DestinationPath . -Force
dir *_pad.py, pad_mapping.py, phrase_pad.py
```
Для живого режима (`dual_live_pad.py`) нужна та же правка номера устройства, что в шаге 6:
```powershell
$f = "dual_live_pad.py"
(Get-Content $f -Raw -Encoding utf8).Replace('device=device,', 'device=int(device) if str(device).isdigit() else device,') | Set-Content $f -Encoding utf8 -NoNewline
Select-String isdigit $f
```
Должна найтись одна строка. Для запуска на файлах эта правка не нужна.

Запуск (сервер в окне №1 как в шаге 7):
```powershell
.venv\Scripts\python.exe dual_wav_pad.py --mic operator.wav --remote client.wav --language ru --print-windows
.venv\Scripts\python.exe dual_live_pad.py --mic-device 1 --remote-device 3 --sample-rate 48000
```
Сохранить фразы в файл. В PowerShell обычное `>` портит русские буквы, поэтому так:
```powershell
$env:PYTHONUTF8 = "1"
cmd /c ".venv\Scripts\python.exe dual_wav_pad.py --mic operator.wav --remote client.wav > phrases.jsonl"
```
Параметры (`--pad-top-n`, `--min-confidence` и т. д.) такие же, как в `zapusk_fraza_pad.md`.

---

## Частые ошибки

- `Could not locate cudnn_ops64_9.dll`, `cublas64_12.dll not found` — сервер или тест запущен без строк `$SP` / `$env:PATH`. Введите их в этом окне ещё раз.
- `uv`, `git` или `ffmpeg` «не является именем командлета» — не перезапустили PowerShell после `winget`.
- `... cannot be loaded because running scripts is disabled` — запустили `.venv\Scripts\activate`. Активировать не нужно, запускайте `.venv\Scripts\python.exe`.
- `metadata_errors` — стоит `av` 19: `uv pip install --python .venv\Scripts\python.exe "av<19"` в той папке, где ошибка.
- `torch.cuda.is_available()` = False — стоит torch без видеокарты, см. шаг 6.
- `CUDA out of memory` — правка `int8_float16` из шага 5 или `--dus-device cpu`.
- `Multiple input devices found` или `No input device matching` — передали имя вместо номера или не сделали правку `isdigit` из шага 6.
- `Invalid sample rate` / `Error opening InputStream` — выбрали номер не из MME; возьмите строку с MME или попробуйте `--sample-rate 44100`.
- Клиента не слышно в выводе — программа созвона выводит звук не в «CABLE Input» (способ Б), или звук идёт в Bluetooth, а выбран «Стерео микшер» (способ А не подходит).
- `No module named ...` — запустили не тем Python или не из той папки.

## Запасной вариант: WSL2 (Linux внутри Windows)

Если с Windows что-то не заводится, сервер и проверку на файлах можно запустить в WSL2 (`wsl --install -d archlinux` или Ubuntu) прямо по Linux-инструкциям: видеокарта NVIDIA там работает с обычным Windows-драйвером. Живой режим со звуком в WSL2 неудобен, поэтому клиент `dual_live.py` лучше запускать в Windows, а сервер в WSL2: он доступен по адресу `127.0.0.1:9090`.
