#!/usr/bin/env bash
# Один раз после git clone WhisperLive: на видеокарте брать int8_float16 вместо float16.
# Нужно для карт с 6–8 ГБ: иначе Large не помещается, Small занимает вдвое больше памяти.
WHISPERLIVE="$HOME/Seti/WhisperLive"
f="$WHISPERLIVE/whisper_live/backend/faster_whisper_backend.py"
if grep -q '"cuda", "int8_float16"' "$f"; then echo "Уже исправлено"; exit 0; fi
sed -i 's/"cuda", "float16"/"cuda", "int8_float16"/' "$f" && echo "Готово: $f"
