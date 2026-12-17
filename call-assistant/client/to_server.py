#!/usr/bin/env python3
"""Мост: фразы «текст + PAD» (JSON-строки от dual_wav_pad.py / dual_live_pad.py)
→ сервер подсказок (emr.py) → подсказки в консоль.

Живой режим (одной командой, через трубу):
  python dual_live_pad.py ... | python to_server.py --call test1
Из готового файла:
  python to_server.py --call test1 phrases.jsonl
Только стандартная библиотека Python, ставить ничего не нужно.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", help="phrases.jsonl (без него — читать stdin)")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--call", default=time.strftime("call-%Y%m%d-%H%M%S"))
    ap.add_argument("--log", help="куда писать ответы сервера (JSON-строки)")
    a = ap.parse_args()

    src = open(a.file, encoding="utf-8") if a.file else sys.stdin
    log = open(a.log, "a", encoding="utf-8") if a.log else None
    print(f"Звонок: {a.call}. Экран: {a.server}/ui?call={a.call}", file=sys.stderr, flush=True)
    for line in src:
        line = line.strip()
        if not line.startswith("{"):
            continue
        ph = json.loads(line)
        ph["call_id"] = a.call
        extra = {k: ph.pop(k) for k in ("top_emotion", "emotions", "windows") if k in ph}
        ph.setdefault("extra", {}).update(extra)
        t0 = time.perf_counter()
        try:
            out = post(a.server + "/api/phrase", ph)
        except (urllib.error.URLError, OSError) as e:
            print(f"[сервер недоступен] {e}", file=sys.stderr, flush=True)
            continue
        ms = (time.perf_counter() - t0) * 1000
        st = out.get("client_state") or {}
        who = "КЛИЕНТ " if out["speaker"] == "client" else "ОПЕРАТОР"
        pad = ph.get("pad") or {}
        pad_s = f"P={pad.get('P', 0):+.2f} A={pad.get('A', 0):+.2f}" if pad else "PAD —"
        print(f"[{ph.get('start', 0):7.1f}s] {who}: {ph['text']}  ({pad_s}, {ms:.0f} мс)", flush=True)
        for h in out["hints"][:3]:
            print(f"      → [{h['level']}] {h['rule_name']}: {h['text']}", flush=True)
        if log:
            out["server_ms"] = round(ms, 1)
            log.write(json.dumps(out, ensure_ascii=False) + "\n")
            log.flush()
    try:
        r = post(a.server + f"/api/calls/{a.call}/end", {})
        if r.get("log"):
            print(f"Итоговый лог звонка: {r['log']}", file=sys.stderr, flush=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
