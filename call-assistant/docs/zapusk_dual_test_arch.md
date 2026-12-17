# Запуск примера преподавателя (dual_test) на Arch Linux

Будет две папки рядом:
- `~/Seti/WhisperLive` — сервер распознавания речи (клонируем с GitHub)
- `~/Seti/whisperlive_dual_test` — пример преподавателя (из архива dual_test.zip)

У каждой папки своё окружение `.venv`. Python всегда запускаем по полному пути `.venv/bin/python`, тогда не важно, какой у вас терминал (bash, zsh или fish) и включено ли окружение.

## Шаг 0. Системные пакеты (один раз)

```
sudo pacman -Syu
sudo pacman -S --needed git base-devel portaudio ffmpeg libpulse uv
```

## Шаг 1. Сервер: установка (один раз)

```
cd ~/Seti
git clone https://github.com/collabora/WhisperLive.git
cd ~/Seti/WhisperLive
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r requirements/server.txt
.venv/bin/python -c "import fastapi, faster_whisper; print('ok')"
```
Последняя команда должна напечатать `ok`.

## Шаг 2. Пример: установка (один раз)

Распакуйте архив, чтобы получилась папка `~/Seti/whisperlive_dual_test`.

```
cd ~/Seti/whisperlive_dual_test
ls
```
В списке должны быть `requirements.txt`, `dual_wav_test.py`, `dual_live.py`. Если их нет, вы не в той папке. Не создавайте `.venv` в папке WhisperLive второй раз.

Если видеокарты NVIDIA нет, сначала поставьте лёгкий PyTorch (иначе скачается несколько гигабайт лишнего):
```
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
```
Дальше (с видеокартой начинайте отсюда, с команды `uv venv`):
```
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python git+https://github.com/collabora/WhisperLive.git
.venv/bin/python -c "from whisper_live.client import StreamingTranscriptionClient; print('ok')"
```

## Шаг 2.5. Три исправления (один раз, проверено на ПК Евгения)

1. У модели DUSHA на Hugging Face нет файла настроек подготовки звука. Берём его от исходной модели microsoft/wavlm-base (в папке, где лежат файлы примера):
```
sed -i 's|AutoFeatureExtractor.from_pretrained(model_name)|AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")|' dual_wav_test.py
sed -i 's|AutoProcessor.from_pretrained(model_id)|AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")|; s|import AutoProcessor|import AutoFeatureExtractor|' dual_live.py
```
2. Сервер должен грузить модель Whisper один раз, общую для всех подключений, иначе две одновременные загрузки падают с ошибкой `disabled_tqdm has no attribute _lock`. Узнаём путь к модели (она скачается при первом вызове):
```
cd ~/Seti/WhisperLive
.venv/bin/python -c "from faster_whisper.utils import download_model; print(download_model('small'))"
```
3. Для видеокарты серверу нужны библиотеки NVIDIA (иначе ошибка `libcublas.so.12 is not found`):
```
uv pip install --python .venv/bin/python nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

## Шаг 3. Запуск сервера (терминал №1, каждый раз)

```
cd ~/Seti/WhisperLive
env LD_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib .venv/bin/python run_server.py --port 9090 --backend faster_whisper --max_clients 4 -fw <путь_к_модели_из_шага_2.5>
```
Сервер не завершается сам, он ждёт подключений. Окно не закрывайте.

## Шаг 4. Проверка на двух файлах (терминал №2)

Две любые русские записи речи: одна «оператор», другая «клиент».
```
cd ~/Seti/whisperlive_dual_test
ffmpeg -i запись1.mp3 -ac 1 -ar 16000 operator.wav
ffmpeg -i запись2.mp3 -ac 1 -ar 16000 client.wav
.venv/bin/python dual_wav_test.py --mic operator.wav --remote client.wav --language ru
```
Первый запуск долгий: скачиваются модель эмоций DUSHA (около 378 МБ) и модель Whisper на сервере. Потом должны пойти строки:
```
[MIC][ASR final] текст оператора
[MIC][EMOTION 0.0-4.0s] эмоция=0.80, ...
[REMOTE][ASR final] текст клиента
[REMOTE][EMOTION 0.0-4.0s] ...
```
Если всё медленно, добавьте в конец `--asr-model base`.

Ошибка `Connection closed normally (code 1000)` в самом конце — не ошибка: файлы закончились, и сервер штатно закрыл соединение.

Эмоции выводятся номерами. Похоже на такой порядок (по карточке модели, по живому тесту LABEL_1 = злость подтвердилась): LABEL_0 нейтрально, LABEL_1 злость, LABEL_2 радость, LABEL_3 грусть, LABEL_4 другое.

## Шаг 5. Живой режим (проверено с Bluetooth-гарнитурой)

1. Найдите источники звука: `pactl list short sources`. Нужны две строки: `bluez_input...` (микрофон гарнитуры, это оператор) и `bluez_output....monitor` (звук в наушниках, это клиент). У Bluetooth микрофон работает только в режиме гарнитуры (Headset/HFP), Дискорд включает его сам.
2. Создайте файл `~/.asoundrc` с двумя понятными именами (подставьте свои имена из шага 1):
```
pcm.mic {
    type pulse
    device "bluez_input.XX:XX:XX:XX:XX:XX"
    hint { show on description "BT mic" }
}
pcm.remote {
    type pulse
    device "bluez_output.XX_XX_XX_XX_XX_XX.1.monitor"
    hint { show on description "BT monitor" }
}
```
3. Проверка: `.venv/bin/python -m sounddevice` — в списке должны быть `mic` и `remote`.
4. Запуск (передавайте имена, а не номера):
```
.venv/bin/python dual_live.py --mic-device mic --remote-device remote --sample-rate 48000
```
Если видеокарта не справляется: `--dus-device cpu` (эмоции на процессоре), `--emotion-hop 4`, или модель Whisper `base` на сервере.

Когда оператор молчит, модель эмоций показывает «другое» около 0.99, это нормально: в окне просто тишина.

## Частые ошибки

- `No module named ...` — запустили не тем Python. Запускайте через `.venv/bin/python` из нужной папки.
- `File not found: requirements.txt` — не та папка, проверьте `pwd` и `ls`.
- Микрофон не открывается, «Device unavailable» — напишите, сделаем два виртуальных входа.
