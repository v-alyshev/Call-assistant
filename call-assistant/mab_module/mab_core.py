import json
import math
import random
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


PadInput = tuple[float, float, float] | Sequence[float] | Mapping[str, float]

FEATURE_NAMES = (
    "base",           # базовый рейтинг фразы
    "P",              # Pleasure (настроение: -1..+1)
    "A",              # Arousal (накал: -1..+1)
    "D",              # Dominance (напор: -1..+1)
    "neg_arousal",    # негатив + высокий накал (злость или паника)
    "neg_dominance",  # негатив + высокий напор (агрессивное давление)
)


def parse_pad(pad: PadInput) -> tuple[float, float, float]:
    """Принимает (P, A, D) или {"P": ..., "A": ..., "D": ...}, ограничивает в [-1, 1]."""
    if isinstance(pad, Mapping):
        p = pad.get("P", pad.get("p"))
        a = pad.get("A", pad.get("a"))
        d = pad.get("D", pad.get("d"))
        if p is None or a is None or d is None:
            raise ValueError(f"В словаре pad должны быть ключи P, A, D. Получено: {pad}")
        vals = (float(p), float(a), float(d))
    elif isinstance(pad, Sequence) and not isinstance(pad, (str, bytes)) and len(pad) == 3:
        vals = (float(pad[0]), float(pad[1]), float(pad[2]))
    else:
        raise ValueError(
            f"pad должен быть кортежем (P, A, D) или словарём {{'P', 'A', 'D'}}. Получено: {pad}"
        )

    return tuple(max(-1.0, min(1.0, v)) for v in vals)  # type: ignore[return-value]


def build_context_vector(pad: tuple[float, float, float]) -> np.ndarray:
    """Строит вектор признаков из чистых координат PAD."""
    p, a, d = pad
    neg_p = max(0.0, -p)
    neg_arousal = neg_p * max(0.0, a)
    neg_dominance = neg_p * max(0.0, d)
    return np.array([1.0, p, a, d, neg_arousal, neg_dominance], dtype=np.float64)


def calc_reward(
    before_pad: tuple[float, float, float],
    after_pad: tuple[float, float, float],
    outcome: str | None = None,
) -> float:
    """
    Считает награду в [0.0, 1.0] по изменению PAD после ответа оператора.
    0.5 = без изменений, >0.5 = клиенту стало лучше, <0.5 = стало хуже.
    """
    bp, ba, bd = before_pad
    ap, aa, ad = after_pad

    delta_p = ap - bp  # рост Pleasure (настроения) — всегда хорошо
    delta_a = ba - aa  # падение Arousal — хорошо, когда клиент в негативе
    delta_d = bd - ad  # снижение Dominance — хорошо, когда клиент агрессивно давил

    negativity = max(0.0, -bp)
    pressure = max(0.0, bd)

    raw = (
        delta_p
        + 0.5 * negativity * delta_a
        + 0.3 * negativity * pressure * delta_d
    )

    if outcome == "resolved":
        raw += 0.5
    elif outcome == "escalated":
        raw -= 0.7

    return round(0.5 + 0.5 * math.tanh(raw / 1.2), 4)


@dataclass
class PendingDecision:
    decision_id: str
    intent: str
    context: np.ndarray
    before_pad: tuple[float, float, float]
    before_confidence: float
    shown_scripts: list[str]
    created_at: float


class ScriptCatalog:
    """Хранит скрипты Евгения из scripts.json и умеет перезагружать их на лету."""

    def __init__(self, scripts_path: str | Path = "scripts.json"):
        self.scripts_path = Path(scripts_path)
        self._data: dict[str, dict[str, dict]] = {}
        self.reload()

    def reload(self) -> dict[str, int]:
        if not self.scripts_path.exists():
            self._data = {}
            return {}

        raw = json.loads(self.scripts_path.read_text(encoding="utf-8"))
        parsed: dict[str, dict[str, dict]] = {}
        for intent, items in raw.items():
            parsed[intent] = {}
            for item in items:
                s_id = item["script_id"]
                parsed[intent][s_id] = {
                    "script_id": s_id,
                    "tone": item.get("tone", "neutral"),
                    "text": item.get("text", ""),
                }
        self._data = parsed
        return {intent: len(bucket) for intent, bucket in self._data.items()}

    def get_ids(self, intent: str) -> list[str]:
        return list(self._data.get(intent, {}).keys())

    def get_meta(self, intent: str, script_id: str) -> dict:
        item = self._data.get(intent, {}).get(script_id)
        if item is not None:
            return item
        return {"script_id": script_id, "tone": "unknown", "text": ""}


class CallCenterBandit:
    """
    Контекстный бандит (LinUCB) чисто на координатах PAD + confidence.
    Готов к прямому импорту в emr.py.
    """

    def __init__(
        self,
        scripts_path: str | Path = "scripts.json",
        storage_path: str | Path = "linucb_weights.json",
        log_path: str | Path = "mab_history.jsonl",
        alpha: float = 0.3,
        decay: float = 0.98,
        min_confidence: float = 0.35,
        pending_ttl_sec: int = 600,
    ):
        self.storage_path = Path(storage_path)
        self.log_path = Path(log_path)
        self.alpha = alpha
        self.decay = decay
        self.min_confidence = min_confidence
        self.pending_ttl_sec = pending_ttl_sec

        self.dim = len(FEATURE_NAMES)
        self._eye = np.eye(self.dim, dtype=np.float64)
        self._b0 = np.zeros(self.dim, dtype=np.float64)
        self._b0[0] = 0.5

        self._lock = threading.Lock()
        self.catalog = ScriptCatalog(scripts_path)
        self.arms: dict[str, dict[str, dict]] = {}
        self._pending: dict[str, PendingDecision] = {}

        self._load()

    def reload_scripts(self) -> dict[str, int]:
        with self._lock:
            return self.catalog.reload()

    def _ensure_arm(self, intent: str, script_id: str) -> dict:
        bucket = self.arms.setdefault(intent, {})
        if script_id not in bucket:
            bucket[script_id] = {
                "A": self._eye.copy(),
                "b": self._b0.copy(),
                "pulls": 0,
            }
        return bucket[script_id]

    def _cleanup_pending(self) -> None:
        now = time.time()
        expired = [
            d_id
            for d_id, dec in self._pending.items()
            if now - dec.created_at > self.pending_ttl_sec
        ]
        for d_id in expired:
            del self._pending[d_id]

    def _score_arm(self, arm: dict, x: np.ndarray) -> tuple[float, float, float]:
        A = arm["A"]
        b = arm["b"]
        theta = np.linalg.solve(A, b)
        pred = float(theta @ x)
        variance = max(0.0, float(x @ np.linalg.solve(A, x)))
        bonus = self.alpha * math.sqrt(variance)
        return pred + bonus, pred, bonus

    def recommend(
        self,
        intent: str,
        pad: PadInput,
        confidence: float = 1.0,
        candidate_scripts: list[str] | None = None,
        top_k: int = 3,
    ) -> dict:
        parsed_pad = parse_pad(pad)
        conf = max(0.0, min(1.0, float(confidence)))
        x = build_context_vector(parsed_pad)

        with self._lock:
            self._cleanup_pending()

            script_ids = candidate_scripts or self.catalog.get_ids(intent)
            if not script_ids:
                raise ValueError(
                    f"Нет доступных скриптов для интента '{intent}'. "
                    "Проверь scripts.json или передай candidate_scripts."
                )

            scored = []
            for script_id in script_ids:
                arm = self._ensure_arm(intent, script_id)
                ucb, pred, bonus = self._score_arm(arm, x)
                scored.append({
                    "script_id": script_id,
                    "ucb": ucb,
                    "pred": pred,
                    "bonus": bonus,
                    "pulls": arm["pulls"],
                    "jitter": random.uniform(0.0, 1e-6),
                })

            # Разделение слотов: (top_k - 1) надёжных + 1 исследовательский
            if top_k == 1 or len(scored) == 1:
                scored.sort(key=lambda item: (item["ucb"], item["jitter"]), reverse=True)
                selected = [{**scored[0], "slot_type": "explore"}]
            else:
                n_exploit = min(top_k - 1, len(scored) - 1)
                by_pred = sorted(
                    scored,
                    key=lambda item: (item["pred"], item["ucb"], item["jitter"]),
                    reverse=True,
                )
                exploit_items = [
                    {**item, "slot_type": "exploit"} for item in by_pred[:n_exploit]
                ]
                used_ids = {item["script_id"] for item in exploit_items}

                remaining = [item for item in scored if item["script_id"] not in used_ids]
                remaining.sort(key=lambda item: (item["ucb"], item["jitter"]), reverse=True)
                explore_items = [{**remaining[0], "slot_type": "explore"}]

                selected = exploit_items + explore_items

            top_ids = [item["script_id"] for item in selected]
            decision_id = uuid.uuid4().hex[:12]
            self._pending[decision_id] = PendingDecision(
                decision_id=decision_id,
                intent=intent,
                context=x,
                before_pad=parsed_pad,
                before_confidence=conf,
                shown_scripts=top_ids,
                created_at=time.time(),
            )

            recommendations = []
            for item in selected:
                meta = self.catalog.get_meta(intent, item["script_id"])
                recommendations.append({
                    "script_id": item["script_id"],
                    "text": meta["text"],
                    "tone": meta["tone"],
                    "slot_type": item["slot_type"],
                    "predicted_reward": round(item["pred"], 3),
                    "exploration_bonus": round(item["bonus"], 3),
                    "ucb_score": round(item["ucb"], 3),
                    "pulls": item["pulls"],
                })

        return {
            "decision_id": decision_id,
            "intent": intent,
            "pad": {"P": parsed_pad[0], "A": parsed_pad[1], "D": parsed_pad[2]},
            "confidence": round(conf, 3),
            "recommendations": recommendations,
        }

    def feedback(
        self,
        decision_id: str,
        chosen_script: str,
        after_pad: PadInput,
        after_confidence: float = 1.0,
        outcome: str | None = None,
    ) -> dict:
        parsed_after = parse_pad(after_pad)
        after_conf = max(0.0, min(1.0, float(after_confidence)))

        with self._lock:
            decision = self._pending.pop(decision_id, None)
            if decision is None:
                raise KeyError(f"decision_id '{decision_id}' не найден или истёк")

            eff_conf = min(decision.before_confidence, after_conf)
            reward = calc_reward(decision.before_pad, parsed_after, outcome=outcome)
            arm = self._ensure_arm(decision.intent, chosen_script)
            x = decision.context

            # Если модель эмоций не уверена (тишина/шум) — не портим веса
            if eff_conf < self.min_confidence:
                _, current_pred, _ = self._score_arm(arm, x)
                self._append_log(
                    decision, chosen_script, parsed_after, eff_conf, outcome, reward, updated=False
                )
                return {
                    "decision_id": decision_id,
                    "intent": decision.intent,
                    "chosen_script": chosen_script,
                    "reward": reward,
                    "effective_confidence": round(eff_conf, 3),
                    "updated": False,
                    "reason": f"confidence {eff_conf:.2f} below threshold {self.min_confidence}",
                    "updated_prediction": round(current_pred, 3),
                    "pulls": arm["pulls"],
                }

            # Взвешенное обновление LinUCB: чем выше confidence, тем сильнее вклад фразы
            decay_factor = self.decay ** eff_conf
            arm["A"] = (
                decay_factor * arm["A"]
                + (1.0 - decay_factor) * self._eye
                + eff_conf * np.outer(x, x)
            )
            arm["b"] = (
                decay_factor * arm["b"]
                + (1.0 - decay_factor) * self._b0
                + eff_conf * reward * x
            )
            arm["pulls"] += 1

            _, new_pred, _ = self._score_arm(arm, x)
            self._save()
            self._append_log(
                decision, chosen_script, parsed_after, eff_conf, outcome, reward, updated=True
            )

        return {
            "decision_id": decision_id,
            "intent": decision.intent,
            "chosen_script": chosen_script,
            "reward": reward,
            "effective_confidence": round(eff_conf, 3),
            "updated": True,
            "updated_prediction": round(new_pred, 3),
            "pulls": arm["pulls"],
        }

    def get_all_stats(self) -> dict:
        with self._lock:
            result = {}
            for intent, bucket in self.arms.items():
                rows = []
                for s_id, arm in bucket.items():
                    theta = np.linalg.solve(arm["A"], arm["b"])
                    meta = self.catalog.get_meta(intent, s_id)
                    rows.append({
                        "script_id": s_id,
                        "tone": meta["tone"],
                        "pulls": arm["pulls"],
                        "weights": {
                            name: round(float(w), 3)
                            for name, w in zip(FEATURE_NAMES, theta)
                        },
                    })
                result[intent] = sorted(rows, key=lambda r: r["pulls"], reverse=True)
            return result

    def _save(self) -> None:
        serializable = {
            intent: {
                s_id: {
                    "A": arm["A"].tolist(),
                    "b": arm["b"].tolist(),
                    "pulls": arm["pulls"],
                }
                for s_id, arm in bucket.items()
            }
            for intent, bucket in self.arms.items()
        }
        tmp = self.storage_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.storage_path)

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        for intent, bucket in raw.items():
            self.arms[intent] = {}
            for s_id, arm in bucket.items():
                A = np.array(arm["A"], dtype=np.float64)
                b = np.array(arm["b"], dtype=np.float64)
                if A.shape == (self.dim, self.dim) and b.shape == (self.dim,):
                    self.arms[intent][s_id] = {
                        "A": A,
                        "b": b,
                        "pulls": int(arm["pulls"]),
                    }

    def _append_log(
        self,
        decision: PendingDecision,
        chosen_script: str,
        after_pad: tuple[float, float, float],
        eff_conf: float,
        outcome: str | None,
        reward: float,
        updated: bool,
    ) -> None:
        record = {
            "ts": round(time.time(), 2),
            "decision_id": decision.decision_id,
            "intent": decision.intent,
            "before_pad": {"P": decision.before_pad[0], "A": decision.before_pad[1], "D": decision.before_pad[2]},
            "after_pad": {"P": after_pad[0], "A": after_pad[1], "D": after_pad[2]},
            "confidence": round(eff_conf, 3),
            "shown": decision.shown_scripts,
            "chosen": chosen_script,
            "outcome": outcome,
            "reward": reward,
            "updated": updated,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Быстрый автономный прогон на чистом PAD ---
if __name__ == "__main__":
    tmp_weights = Path("test_pad_weights.json")
    tmp_log = Path("test_pad_log.jsonl")
    for p in (tmp_weights, tmp_log):
        if p.exists():
            p.unlink()

    bandit = CallCenterBandit(
        scripts_path="scripts.json",
        storage_path=tmp_weights,
        log_path=tmp_log,
    )
    intent = "delivery_delay"

    def simulate_reaction(script_id: str, pad: tuple[float, float, float]) -> tuple[float, float, float]:
        p, a, d = pad
        n = lambda: random.gauss(0, 0.08)
        if script_id == "empathy_01":
            # Гасит агрессивного (P < -0.3, A > 0.3, D > 0.2)
            if p < -0.3 and a > 0.3 and d > 0.2:
                return (p + 0.9 + n(), a - 0.8 + n(), d - 0.7 + n())
            return (p + 0.1 + n(), a + n(), d + n())
        if script_id == "discount_03":
            # Лучше всех работает на расстроенных/тревожных без агрессии (P < -0.3, D <= 0.2)
            if p < -0.3 and d <= 0.2:
                return (p + 0.9 + n(), a - 0.3 + n(), d + 0.2 + n())
            return (p + 0.3 + n(), a - 0.2 + n(), d - 0.1 + n())
        if script_id == "formal_02":
            # Идеален для спокойных (P >= -0.2)
            if p >= -0.2:
                return (p + 0.6 + n(), a + n(), d + n())
            return (p - 0.3 + n(), a + 0.3 + n(), d + 0.3 + n())
        # strict_04 — провальный
        return (p - 0.6 + n(), a + 0.5 + n(), d + 0.5 + n())

    skipped = 0
    for _ in range(450):
        pad = (random.uniform(-1.0, 0.8), random.uniform(-0.8, 1.0), random.uniform(-0.8, 1.0))
        # 10% звонков имитируем шум с низким confidence
        conf = random.uniform(0.05, 0.3) if random.random() < 0.1 else random.uniform(0.6, 1.0)
        rec = bandit.recommend(intent=intent, pad=pad, confidence=conf)
        chosen = rec["recommendations"][0]["script_id"]
        after_pad = simulate_reaction(chosen, pad)
        fb = bandit.feedback(rec["decision_id"], chosen, after_pad=after_pad, after_confidence=conf)
        if not fb["updated"]:
            skipped += 1

    print(f"Пропущено шумных фраз (low confidence): {skipped}")

    cases = [
        ("Агрессивный (орёт и давит)", (-0.8, 0.8, 0.7)),
        ("Расстроенный / растерян",    (-0.7, 0.1, -0.5)),
        ("Спокойный клиент",           (0.2, -0.1, 0.0)),
    ]
    print("\n=== Проверка выбора на чистом PAD ===")
    for name, pad in cases:
        res = bandit.recommend(intent=intent, pad=pad, confidence=0.9)
        top = " | ".join(
            f"{r['script_id']}[{r['slot_type']}]={r['predicted_reward']:.2f}"
            for r in res["recommendations"]
        )
        print(f"{name:28s} -> {top}")