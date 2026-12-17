# Два независимых аудиоканала: WhisperLive + WavLM-DUSHA

## Архитектура

```text
MIC input ── capture queue ──┬── WhisperLive session MIC ── partial/final text
                             └── DUSHA emotion window MIC ── emotion labels

REMOTE input ─ capture queue ─┬── WhisperLive session REMOTE ─ partial/final text
                              └── DUSHA emotion window REMOTE ─ emotion labels
```

**Диаризация не используется и не нужна:** источники уже разделены устройствами/каналами. Модель DUSHA здесь классифицирует эмоции речи, а не устанавливает личность говорящего. Оба WhisperLive-клиента имеют независимые WebSocket-сеансы; очереди и вывод маркированы `MIC`/`REMOTE`.

## 1. Установка

Python 3.10–3.12 рекомендуется; версии Torch/Transformers зависят от вашей CUDA и платформы.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux:
source .venv/bin/activate

python -m pip install -U pip
pip install -r requirements.txt
```

Для Linux может понадобиться PortAudio development package (например, `sudo apt install portaudio19-dev`).

## 2. WhisperLive server

В отдельном окружении/терминале установите и запустите сервер Collabora WhisperLive с faster-whisper backend. Пример из проекта:

```bash
python run_server.py --port 9090 --backend faster_whisper --max_clients 4
```

Клиентский код использует актуальный `StreamingTranscriptionClient`, передаёт mono 16-kHz PCM int16 и получает partial/committed callbacks. Установите client/server из совместимых версий WhisperLive.

## 3. Найти устройства

```bash
python -m sounddevice
```

В выводе найдите input device для микрофона и input device для line-in/loopback удалённого собеседника. Номера устройств могут изменяться после переподключения.

На Windows loopback может быть представлен устройством WASAPI loopback или виртуальным аудиокабелем. Само приложение не создаёт loopback-устройство.

## 4. Запуск live

```bash
python dual_live.py --mic-device 1 --remote-device 4
```

Если устройства не поддерживают 16 kHz напрямую, задайте доступную частоту захвата; скрипт перед подачей в модели ресемплирует оба потока в 16 kHz:

```bash
python dual_live.py --mic-device 1 --remote-device 4 --sample-rate 48000
```

Параметры:

- `--host`, `--port` — WhisperLive server, по умолчанию `127.0.0.1:9090`
- `--language ru` — язык распознавания (по умолчанию русский)
- `--asr-model small` — размер Whisper модели
- `--block-seconds 0.2` — размер блока захвата/отправки
- `--dus-device cuda` или `cpu`
- `--emotion-window 4` — окно эмоции, секунды
- `--emotion-hop 2` — период нового результата, секунды
- `--dus-model` — ID модели Hugging Face

Первый запуск загрузит веса DUSHA с Hugging Face (около 378 MB для указанной модели).

## 5. Проверка на WAV до live-захвата

Если нужно проверить два независимых источника из файлов:

```bash
python dual_wav_test.py --mic mic.wav --remote remote.wav \
  --host 127.0.0.1 --port 9090 --language ru
```

WAV можно иметь с разными исходными частотами; обработчик приводит их к mono 16 kHz.

## Важные замечания

- В sounddevice callback выполняется только копирование и помещение блока в очередь. WebSocket и нейросети работают в отдельных потоках.
- Каждая дорожка имеет собственные очереди и WhisperLive-сессию.
- Входы должны быть реально независимыми. Если драйвер/виртуальный кабель уже смешал MIC и REMOTE в один сигнал, код не сможет восстановить физическое разделение.
- Эмоция — прогноз на аудиоокне, не метка каждого слова и не медицинская/психологическая оценка. Окно может содержать паузу или несколько интонаций.
- При переполнении очереди выводится предупреждение и блок пропускается. Для долгого запуска контролируйте эти сообщения и нагрузку.
- Перед использованием в реальном разговоре проверьте качество, задержку и правовые требования к записи/обработке аудио.

## Файлы

- `dual_live.py` — live capture двух устройств + ASR + эмоции
- `dual_wav_test.py` — проверка на двух WAV
- `sounddevice_capture_notes.py` — короткий reference по двум InputStream
- `requirements.txt` — клиентские зависимости
