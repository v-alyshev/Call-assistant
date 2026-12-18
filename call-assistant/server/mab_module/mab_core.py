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


def normalize_intent(intent: str | None) -> str:
    """Если SLM Олега ещё не подключена (intent=None), работаем в общем пространстве."""
    if intent is None:
        return "default"
    cleaned = str(intent).strip()
    return cleaned if cleaned else "default"


def parse_pad(pad: PadInput | None) -> tuple[float, float, float] | None:
    """
    Принимает (P, A, D), {"P": ..., "A": ..., "D": ...} или None (тишина/шум).
    Ограничивает значения в [-1.0, 1.0].
    """
    if pad is None:
        return None

    if isinstance(pad, Mapping):
        p = pad.get("P", pad.get("p"))
        a = pad.get("A", pad.get("a"))
        d = pad.get("D", pad.get("d"))
        if p is None or a is None or d is None:
            return None
        vals = (float(p), float(a), float(d))
    elif isinstance(pad, Sequence) and not isinstance(pad, (str, bytes)) and len(pad) == 3:
        if any(v is None for v in pad):
            return None
        vals = (float(pad[0]), float(pad[1]), float(pad[2]))
    else:
        raise ValueError(
            f"pad должен быть (P, A, D), словарём {{'P','A','D'}} или None. Получено: {pad}"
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

    delta_p = ap - bp  # рост Pleasure (настроения) — всегда плюс
    delta_a = ba - aa  # падение Arousal — плюс, когда клиент в негативе
    delta_d = bd - ad  # снижение Dominance — плюс, когда клиент агрессивно давил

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

    return round(0.5 + 0.5 * math.tanh(raw / 0.5), 4)


@dataclass
class PendingDecision:
    decision_id: str
    intent: str
    context: np.ndarray
    before_pad: tuple[float, float, float] | None
    before_confidence: float
    shown_scripts: list[str]
    created_at: float


class ScriptCatalog:
    """Опциональный каталог скриптов (scripts.json). Если файла нет — просто пустой."""

    def __init__(self, scripts_path: str | Path | None = "scripts.json"):
        self.scripts_path = Path(scripts_path) if scripts_path else None
        self._data: dict[str, dict[str, dict]] = {}
        self.reload()

    def reload(self) -> dict[str, int]:
        if self.scripts_path is None or not self.scripts_path.exists():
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
        return {"script_id": script_id, "tone": None, "text": None}


class CallCenterBandit:
    """
    Контекстный бандит (LinUCB) на координатах PAD + confidence.
    Умеет ранжировать переданные candidate_scripts из Rule Engine (emr.py)
    или брать скрипты по intent из scripts.json.
    """

    def __init__(
        self,
        scripts_path: str | Path | None = "scripts.json",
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

    def _ensure_arm(self, intent_key: str, script_id: str) -> dict:
        bucket = self.arms.setdefault(intent_key, {})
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
        intent: str | None = None,
        pad: PadInput | None = None,
        confidence: float = 1.0,
        candidate_scripts: Sequence[str] | None = None,
        top_k: int | None = 3,
    ) -> dict:
        intent_key = normalize_intent(intent)
        parsed_pad = parse_pad(pad)

        # Если pad=None (тишина/шум) — ранжируем по нейтральному контексту, но не учимся на нём
        if parsed_pad is None:
            effective_pad = (0.0, 0.0, 0.0)
            conf = 0.0
            pad_out = None
        else:
            effective_pad = parsed_pad
            conf = max(0.0, min(1.0, float(confidence)))
            pad_out = {"P": parsed_pad[0], "A": parsed_pad[1], "D": parsed_pad[2]}

        x = build_context_vector(effective_pad)

        with self._lock:
            self._cleanup_pending()

            if candidate_scripts:
                # Сохраняем порядок и убираем случайные дубликаты
                script_ids = list(dict.fromkeys(str(s) for s in candidate_scripts))
            else:
                script_ids = self.catalog.get_ids(intent_key)

            if not script_ids:
                raise ValueError(
                    f"Нет кандидатов для ранжирования (intent='{intent_key}'). "
                    "Передай candidate_scripts или заполни scripts.json."
                )

            scored = []
            for script_id in script_ids:
                arm = self._ensure_arm(intent_key, script_id)
                ucb, pred, bonus = self._score_arm(arm, x)
                scored.append({
                    "script_id": script_id,
                    "ucb": ucb,
                    "pred": pred,
                    "bonus": bonus,
                    "pulls": arm["pulls"],
                    "jitter": random.uniform(0.0, 1e-6),
                })

            k = len(scored) if top_k is None else max(1, min(top_k, len(scored)))

            if k == 1 or len(scored) == 1:
                scored.sort(key=lambda item: (item["ucb"], item["jitter"]), reverse=True)
                selected = [{**scored[0], "slot_type": "explore"}]
            else:
                # 1–2 места — самые надёжные (exploit), 3-е место — проверка нового (explore),
                # всё что ниже (если top_k > 3) — остаток по прогнозу
                n_exploit = min(2, k - 1)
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
                explore_item = {**remaining[0], "slot_type": "explore"}

                tail = sorted(
                    remaining[1:],
                    key=lambda item: (item["pred"], item["ucb"], item["jitter"]),
                    reverse=True,
                )
                tail_items = [{**item, "slot_type": "exploit"} for item in tail]

                selected = (exploit_items + [explore_item] + tail_items)[:k]

            top_ids = [item["script_id"] for item in selected]
            decision_id = uuid.uuid4().hex[:12]
            self._pending[decision_id] = PendingDecision(
                decision_id=decision_id,
                intent=intent_key,
                context=x,
                before_pad=parsed_pad,
                before_confidence=conf,
                shown_scripts=top_ids,
                created_at=time.time(),
            )

            recommendations = []
            for item in selected:
                meta = self.catalog.get_meta(intent_key, item["script_id"])
                rec_item = {
                    "script_id": item["script_id"],
                    "slot_type": item["slot_type"],
                    "predicted_reward": round(item["pred"], 3),
                    "exploration_bonus": round(item["bonus"], 3),
                    "ucb_score": round(item["ucb"], 3),
                    "pulls": item["pulls"],
                }
                if meta["text"] is not None:
                    rec_item["text"] = meta["text"]
                if meta["tone"] is not None:
                    rec_item["tone"] = meta["tone"]
                recommendations.append(rec_item)

        return {
            "decision_id": decision_id,
            "intent": intent_key,
            "pad": pad_out,
            "confidence": round(conf, 3),
            "recommendations": recommendations,
        }

    def feedback(
        self,
        decision_id: str,
        chosen_script: str,
        after_pad: PadInput | None,
        after_confidence: float = 1.0,
        outcome: str | None = None,
    ) -> dict:
        parsed_after = parse_pad(after_pad)
        after_conf = 0.0 if parsed_after is None else max(0.0, min(1.0, float(after_confidence)))

        with self._lock:
            decision = self._pending.pop(decision_id, None)
            if decision is None:
                raise KeyError(f"decision_id '{decision_id}' не найден или истёк")

            script_id = str(chosen_script)
            arm = self._ensure_arm(decision.intent, script_id)
            x = decision.context

            # Тишина или шум до/после ответа — безопасно пропускаем обучение
            if decision.before_pad is None or parsed_after is None:
                _, current_pred, _ = self._score_arm(arm, x)
                self._append_log(
                    decision, script_id, parsed_after, 0.0, outcome, None, updated=False
                )
                return {
                    "decision_id": decision_id,
                    "intent": decision.intent,
                    "chosen_script": script_id,
                    "reward": None,
                    "effective_confidence": 0.0,
                    "updated": False,
                    "reason": "before_pad or after_pad is None",
                    "updated_prediction": round(current_pred, 3),
                    "pulls": arm["pulls"],
                }

            eff_conf = min(decision.before_confidence, after_conf)
            reward = calc_reward(decision.before_pad, parsed_after, outcome=outcome)

            if eff_conf < self.min_confidence:
                _, current_pred, _ = self._score_arm(arm, x)
                self._append_log(
                    decision, script_id, parsed_after, eff_conf, outcome, reward, updated=False
                )
                return {
                    "decision_id": decision_id,
                    "intent": decision.intent,
                    "chosen_script": script_id,
                    "reward": reward,
                    "effective_confidence": round(eff_conf, 3),
                    "updated": False,
                    "reason": f"confidence {eff_conf:.2f} below threshold {self.min_confidence}",
                    "updated_prediction": round(current_pred, 3),
                    "pulls": arm["pulls"],
                }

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
                decision, script_id, parsed_after, eff_conf, outcome, reward, updated=True
            )

        return {
            "decision_id": decision_id,
            "intent": decision.intent,
            "chosen_script": script_id,
            "reward": reward,
            "effective_confidence": round(eff_conf, 3),
            "updated": True,
            "updated_prediction": round(new_pred, 3),
            "pulls": arm["pulls"],
        }

    def get_all_stats(self) -> dict:
        with self._lock:
            result = {}
            for intent_key, bucket in self.arms.items():
                rows = []
                for s_id, arm in bucket.items():
                    theta = np.linalg.solve(arm["A"], arm["b"])
                    rows.append({
                        "script_id": s_id,
                        "pulls": arm["pulls"],
                        "weights": {
                            name: round(float(w), 3)
                            for name, w in zip(FEATURE_NAMES, theta)
                        },
                    })
                result[intent_key] = sorted(rows, key=lambda r: r["pulls"], reverse=True)
            return result

    def _save(self) -> None:
        serializable = {
            intent_key: {
                s_id: {
                    "A": arm["A"].tolist(),
                    "b": arm["b"].tolist(),
                    "pulls": arm["pulls"],
                }
                for s_id, arm in bucket.items()
            }
            for intent_key, bucket in self.arms.items()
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
        for intent_key, bucket in raw.items():
            self.arms[intent_key] = {}
            for s_id, arm in bucket.items():
                A = np.array(arm["A"], dtype=np.float64)
                b = np.array(arm["b"], dtype=np.float64)
                if A.shape == (self.dim, self.dim) and b.shape == (self.dim,):
                    self.arms[intent_key][s_id] = {
                        "A": A,
                        "b": b,
                        "pulls": int(arm["pulls"]),
                    }

    def _append_log(
        self,
        decision: PendingDecision,
        chosen_script: str,
        after_pad: tuple[float, float, float] | None,
        eff_conf: float,
        outcome: str | None,
        reward: float | None,
        updated: bool,
    ) -> None:
        record = {
            "ts": round(time.time(), 2),
            "decision_id": decision.decision_id,
            "intent": decision.intent,
            "before_pad": (
                {"P": decision.before_pad[0], "A": decision.before_pad[1], "D": decision.before_pad[2]}
                if decision.before_pad is not None
                else None
            ),
            "after_pad": (
                {"P": after_pad[0], "A": after_pad[1], "D": after_pad[2]}
                if after_pad is not None
                else None
            ),
            "confidence": round(eff_conf, 3),
            "shown": decision.shown_scripts,
            "chosen": chosen_script,
            "outcome": outcome,
            "reward": reward,
            "updated": updated,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")