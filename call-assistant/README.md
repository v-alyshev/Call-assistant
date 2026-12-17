# Помощник оператора колл-центра

Слушает разговор оператора с клиентом, распознаёт речь, оценивает эмоции клиента в координатах PAD
(приятность, возбуждение, контроль) и показывает оператору подсказки.

```
звук оператора ─┐                                     ┌─> экран оператора /ui
                ├─> WhisperLive (текст) ─┐             │
звук клиента  ──┘   WavLM → PAD ─────────┴─> to_server ─> сервер подсказок emr.py ─> логи logs/calls
```

## Папки
| Папка | Что там |
|---|---|
| `server/` | сервер подсказок `emr.py` (FastAPI), демо-правила, страницы сайта |
| `client/` | распознавание + эмоции → «фраза + PAD» (`dual_wav_pad.py` для записей, `dual_live_pad.py` для живого звука), мост `to_server.py` |
| `client/original/` | исходный пример преподавателя (для сравнения) |
| `scripts/windows/`, `scripts/linux/` | скрипты запуска |
| `tools/` | проверка дообученной модели Whisper на файле |
| `audio/` | записи для тестовых прогонов (в git не попадают) |
| `logs/calls/` | итоговые логи звонков (пишет сервер) |
| `logs/answers/` | ответы сервера на каждую фразу (пишет мост) |
| `logs/run/` | вывод серверов при запуске через `start_all.sh` |
| `docs/` | формат данных и инструкции |

Модели и WhisperLive лежат вне проекта (по умолчанию `C:\Seti\...` или `~/Seti/...`, пути — в константах скриптов).

## Установка (один раз)
Нужны: Python 3.10–3.12, [uv](https://docs.astral.sh/uv/), git, ffmpeg, драйвер NVIDIA.

**Сервер подсказок**
```
cd server
uv venv .venv
uv pip install --python .venv -r requirements.txt
```

**Клиент**
```
cd client
uv venv .venv
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt
```

**WhisperLive (сервер распознавания)** — рядом с моделями, не внутри проекта:
```
git clone https://github.com/collabora/WhisperLive C:\Seti\WhisperLive     # Linux: ~/Seti/WhisperLive
cd C:\Seti\WhisperLive
uv venv .venv
uv pip install --python .venv -r requirements/server.txt
uv pip install --python .venv nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" "av<19"
```
Затем один раз `scripts/windows/patch_whisperlive.ps1` (Linux: `scripts/linux/patch_whisperlive.sh`) — переводит WhisperLive на int8_float16, чтобы модели влезали в 6–8 ГБ видеопамяти.

## Запуск
Все настройки (порты, пути к моделям, режим записи/живого звука, номера устройств) — **в начале каждого скрипта**, рядом в комментариях перечислены другие варианты.

| Что | Windows (двойной щелчок) | Linux |
|---|---|---|
| Всё сразу | `scripts\windows\start_all.bat` | `scripts/linux/start_all.sh` |
| Сервер подсказок | `start_hints.bat` | `start_hints.sh` |
| Распознавание речи | `start_whisper.bat` | `start_whisper.sh` |
| Прогон звонка | `start_run.bat` | `start_run.sh` |

`start_all` поднимает оба сервера, ждёт их, открывает http://127.0.0.1:8000/ и запускает прогон.
Для прогона записей положите `operator.wav` и `client.wav` в `audio/`. Для живого звонка поставьте `MODE` = `live` в `start_run`.

После прогона: экран — http://127.0.0.1:8000/ui, логи звонков — http://127.0.0.1:8000/logs.

## Документы
- [Формат данных](docs/format_dannyh.md)
- [Запуск под Windows подробно](docs/zapusk_windows.md), [под Arch](docs/zapusk_dual_test_arch.md), [фраза + PAD](docs/zapusk_fraza_pad.md), [проверка дообученного Whisper](docs/test_whisper_finetuned.md)
