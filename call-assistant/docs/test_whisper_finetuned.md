# Минимальный тест дообученного Whisper Large: новый ноутбук с нуля (Arch, zsh, NVIDIA)

Итог: одна папка `~/Seti/whisper-ft`, в ней модель, своё окружение `.venv` и скрипт теста.
Python всегда запускаем по полному пути `.venv/bin/python`, так что включать окружение не нужно.

## Шаг 0. Драйвер видеокарты (один раз)

```zsh
sudo pacman -Syu
lspci | grep -i nvidia          # посмотреть модель видеокарты
```
- Видеокарта RTX 20xx или новее (так у почти всех современных ноутбуков):
  ```zsh
  sudo pacman -S --needed nvidia-open nvidia-utils
  ```
  Если ядро не стандартное `linux` (например, `linux-zen` или `linux-lts`), вместо `nvidia-open` ставьте `nvidia-open-dkms` и `linux-zen-headers` (или заголовки своего ядра).
- Перезагрузитесь: `sudo reboot`
- Проверка: `nvidia-smi` должен показать видеокарту и объём видеопамяти (строка `MiB`). Запомните объём, он пригодится в шаге 4.

Отдельно ставить CUDA из pacman **не нужно**: нужные библиотеки поставятся в окружение в шаге 2.

## Шаг 1. Системные пакеты (один раз)
```zsh
sudo pacman -S --needed git base-devel ffmpeg curl jq uv
```

## Шаг 2. Окружение Python (один раз)
```zsh
mkdir -p ~/Seti/whisper-ft/model && cd ~/Seti/whisper-ft
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python faster-whisper "av<19" nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
.venv/bin/python -c "import faster_whisper, ctranslate2; print('ok', ctranslate2.get_cuda_device_count())"
```
Должно напечатать `ok 1`. Если `ok 0`, значит драйвер не видит видеокарту, и нужно вернуться к шагу 0.

## Шаг 3. Скачать модель (только нужная папка, ~3,1 ГБ)
На Яндекс.Диске две папки с одной и той же моделью. Нужна только `whisper-ctranslate` (готовый формат для faster-whisper). Папку `whisper-finetuned-manual` (6,2 ГБ) не качаем: она нужна только для будущего дообучения.
```zsh
cd ~/Seti/whisper-ft/model
KEY="https://disk.yandex.ru/d/DS8tRWFREPrfIA"
for f in config.json model.bin preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt vocabulary.json; do
  URL=$(curl -sG "https://cloud-api.yandex.net/v1/disk/public/resources/download" \
        --data-urlencode "public_key=$KEY" --data-urlencode "path=/whisper-ctranslate/$f" | jq -r .href)
  curl -L -C - -o "$f" "$URL"
done
ls -lh
```
`model.bin` должен весить около 2,9 ГиБ. Если скачивание оборвалось, запустите тот же цикл ещё раз: файл докачается.

## Шаг 4. Скрипт теста
Создайте файл `~/Seti/whisper-ft/test_ft.py`:
```python
import sys, time
from faster_whisper import WhisperModel

model_dir, wav = sys.argv[1], sys.argv[2]
ctype = sys.argv[3] if len(sys.argv) > 3 else "int8_float16"

t = time.time()
model = WhisperModel(model_dir, device="cuda", compute_type=ctype)
print(f"загрузка: {time.time()-t:.1f} с ({ctype})")

t = time.time()
segments, info = model.transcribe(wav, language="ru", beam_size=1, vad_filter=True)
for s in segments:
    print(f"[{s.start:6.2f} – {s.end:6.2f}] {s.text}")
print(f"распознавание: {time.time()-t:.1f} с, длина аудио {info.duration:.1f} с")
```

## Шаг 5. Запуск
Подготовьте любую русскую запись (лучше ваш разговор, на таких модель и учили):
```zsh
cd ~/Seti/whisper-ft
ffmpeg -i запись.mp3 -ac 1 -ar 16000 test.wav
```
Запуск (одна строка, `LD_LIBRARY_PATH` подсказывает, где лежат библиотеки NVIDIA из шага 2):
```zsh
SP=$PWD/.venv/lib/python3.12/site-packages/nvidia
LD_LIBRARY_PATH=$SP/cublas/lib:$SP/cudnn/lib .venv/bin/python test_ft.py model test.wav int8_float16
```

Какой режим выбрать по объёму видеопамяти из `nvidia-smi`:
| Видеопамять | Последний параметр | Примерно занимает |
|---|---|---|
| 8 ГБ и больше | `float16` (самое точное) | ~4,5 ГБ |
| 4–6 ГБ | `int8_float16` (по умолчанию) | ~2,5–3 ГБ |
| меньше 4 ГБ | `int8` | чуть меньше, чем выше |

Модель сама переходит в выбранный режим при загрузке, заранее конвертировать ничего не нужно.

Ожидаемый вывод:
```
загрузка: 10.3 с (int8_float16)
[  0.00 –   3.12]  Здравствуйте, чем могу помочь?
...
распознавание: 4.1 с, длина аудио 30.0 с
```

## Частые ошибки
- `libcublas.so.12 is not found` или `libcudnn...`: запустили без `LD_LIBRARY_PATH`, используйте команду из шага 5 целиком.
- `CUDA out of memory`: возьмите режим строкой ниже в таблице.
- `CUDA driver version is insufficient` или `ok 0` в шаге 2: драйвер не загрузился, перезагрузитесь и проверьте `nvidia-smi`.
- `No module named faster_whisper`: запустили системным Python, нужно `.venv/bin/python`.
- `open() got an unexpected keyword argument 'metadata_errors'`: слишком новая библиотека чтения звука (av 19). Исправление: `uv pip install --python .venv/bin/python "av<19"`.
