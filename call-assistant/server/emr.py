# emotional_rule_engine.py
import re
import json
import uuid
import asyncio
import aiofiles
import logging
import math
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, asdict
from enum import Enum
from functools import lru_cache
from mab_module.mab_core import CallCenterBandit

# ==================== МОДЕЛИ ДАННЫХ ====================

class Speaker(Enum):
    CLIENT = "client"
    OPERATOR = "operator"

class OutcomeType(Enum):
    SUCCESS = "success"
    FAILURE = "failure" 
    NEUTRAL = "neutral"

@dataclass
class PADState:
    pleasure: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0

@dataclass
class SuggestedResponse:
    text: str
    tone: str

@dataclass
class ApplicationHistory:
    timestamp: str
    confidence: float
    turn_id: str
    speaker: str
    outcome: str
    emotional_delta: Optional[PADState] = None

@dataclass
class Trigger:
    client_keywords: Optional[List[str]] = None
    not_keywords: Optional[List[str]] = None
    client_emotion_pre: Optional[Dict[str, float]] = None
    min_text_length: Optional[int] = None
    min_turn_number: Optional[int] = None
    required_previous_speaker: Optional[str] = None
    operator_speech_pattern: Optional[str] = None
    context_window: Optional[int] = 3
    client_intents: Optional[List[str]] = None

@dataclass
class Rule:
    rule_id: str
    name: str
    description: str
    trigger: Trigger
    action: str
    suggested_responses: List[SuggestedResponse]
    feedback_to_operator: str
    status: str = "experimental"
    level: str = "B"
    confidence_threshold: float = 0.5
    success_count: int = 0
    failure_count: int = 0
    neutral_count: int = 0
    total_applications: int = 0
    threshold: int = 3
    downgrade_threshold: int = 2
    created_at: str = None
    updated_at: Optional[str] = None
    application_history: List[ApplicationHistory] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        if self.application_history is None:
            self.application_history = []

@dataclass
class TranscriptTurn:
    turn_id: str
    speaker: str
    text: str
    timestamp: str

@dataclass
class DialogTurn:
    turn_id: str
    speaker: str
    text: str
    timestamp: datetime
    emotional_state: Optional[PADState]  # None — эмоцию не определить (тишина, шум)
    intent: Optional[str] = None

@dataclass
class PerformanceMetrics:
    rule_checks: int = 0
    rule_matches: int = 0
    avg_processing_time: float = 0.0
    last_processing_time: float = 0.0
    total_processing_time: float = 0.0

@dataclass
class RulePerformance:
    success: int = 0
    failure: int = 0
    neutral: int = 0
    total_confidence: float = 0.0
    count: int = 0

# ==================== НАСТРОЙКА ЛОГИРОВАНИЯ ====================

def setup_logging(level: str = "INFO", json_format: bool = False):
    """Настройка структурированного логирования"""
    logger = logging.getLogger("EmotionalRuleEngine")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Очистка существующих обработчиков
    logger.handlers.clear()
    
    handler = logging.StreamHandler(sys.stdout)
    
    if json_format:
        try:
            import pythonjsonlogger.jsonlogger as jsonlogger
            formatter = jsonlogger.JsonFormatter(
                '%(asctime)s %(name)s %(levelname)s %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        except ImportError:
            # Fallback to standard JSON formatting
            class JsonFormatter(logging.Formatter):
                def format(self, record):
                    log_entry = {
                        "timestamp": self.formatTime(record),
                        "logger": record.name,
                        "level": record.levelname,
                        "message": record.getMessage(),
                    }
                    if hasattr(record, 'extra_data'):
                        log_entry.update(record.extra_data)
                    return json.dumps(log_entry, ensure_ascii=False)
            
            formatter = JsonFormatter(datefmt='%Y-%m-%d %H:%M:%S')
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    # Предотвращение дублирования логов
    logger.propagate = False
    
    return logger

# ==================== СЕРВИС КОНФИГУРАЦИИ ====================

class ConfigService:
    """Сервис конфигурации для синонимов и настроек"""
    
    def __init__(self, config_path: str = None):
        self.config_path = config_path or "synonyms_config.json"
        self.demo_config_path = "demo_synonyms.json"
        self.config_data = {}
        self._logger = logging.getLogger("ConfigService")
    
    async def load_config(self):
        """Загрузка конфигурации синонимов с fallback на демо данные"""
        # Сначала пробуем загрузить основной конфиг
        try:
            async with aiofiles.open(self.config_path, 'r', encoding='utf-8') as f:
                data = await f.read()
                self.config_data = json.loads(data)
            self._logger.info(f"Configuration loaded from {self.config_path}")
            return
            
        except FileNotFoundError:
            self._logger.warning(f"Main config {self.config_path} not found, trying demo config")
            
        except json.JSONDecodeError as e:
            self._logger.error(f"Invalid JSON in main config: {e}, trying demo config")
        
        # Если основной не загрузился - пробуем демо конфиг
        try:
            async with aiofiles.open(self.demo_config_path, 'r', encoding='utf-8') as f:
                data = await f.read()
                self.config_data = json.loads(data)
            self._logger.info(f"Demo configuration loaded from {self.demo_config_path}")
            
            # Копируем демо конфиг в основной для будущего использования
            await self.save_config()
            self._logger.info(f"Demo config copied to {self.config_path}")
            
        except FileNotFoundError:
            self._logger.error(f"Demo config {self.demo_config_path} also not found")
            raise FileNotFoundError(
                f"Neither main config ({self.config_path}) nor demo config ({self.demo_config_path}) found"
            )
    
    async def save_config(self):
        """Сохранение конфигурации"""
        try:
            async with aiofiles.open(self.config_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(self.config_data, indent=2, ensure_ascii=False))
            self._logger.debug(f"Configuration saved to {self.config_path}")
        except Exception as e:
            self._logger.error(f"Failed to save config: {e}")
            raise
    
    def get_synonyms_for_word(self, word: str) -> List[str]:
        """Получение синонимов для слова"""
        for cluster in self.config_data.get("synonymClusters", []):
            if cluster.get("coreKeyword") == word:
                return [cluster["coreKeyword"]] + cluster.get("synonyms", [])
        return [word]
    
    def get_cluster_weight(self, word: str) -> float:
        """Получение веса кластера"""
        for cluster in self.config_data.get("synonymClusters", []):
            if cluster.get("coreKeyword") == word:
                return cluster.get("weight", 1.0)
        return 1.0
    
    def validate_config(self) -> Dict[str, Any]:
        """Валидация конфигурации"""
        errors = []
        
        if "synonymClusters" not in self.config_data:
            errors.append("Missing synonymClusters section")
        
        for i, cluster in enumerate(self.config_data.get("synonymClusters", [])):
            if "coreKeyword" not in cluster:
                errors.append(f"Cluster {i} missing coreKeyword")
            if "synonyms" not in cluster:
                errors.append(f"Cluster {i} missing synonyms")
            elif not isinstance(cluster["synonyms"], list):
                errors.append(f"Cluster {i} synonyms should be a list")
        
        return {
            "valid": len(errors) == 0,
            "errors": errors
        }
    
    def get_synonyms_config(self) -> Dict[str, Any]:
        """Получение всей конфигурации синонимов"""
        return self.config_data.copy()

    async def load_demo_config(self):
        """Принудительная загрузка демо конфигурации"""
        try:
            async with aiofiles.open(self.demo_config_path, 'r', encoding='utf-8') as f:
                data = await f.read()
                self.config_data = json.loads(data)
            
            await self.save_config()
            self._logger.info("Demo config loaded and saved as main config")
            
        except FileNotFoundError:
            self._logger.error(f"Demo config file {self.demo_config_path} not found")
            raise

# ==================== ОСНОВНОЙ ДВИЖОК ====================

def _with_lock(func):
    """Декоратор: метод движка выполняется под self._lock.

    ВАЖНО: asyncio.Lock не повторный. Метод под замком не должен вызывать
    другой метод под замком (иначе программа зависнет навсегда).
    """
    import functools

    @functools.wraps(func)
    async def wrapper(self, *args, **kwargs):
        async with self._lock:
            return await func(self, *args, **kwargs)
    return wrapper


class EmotionalRuleEngine:
    """
    Движок эмоциональных правил для анализа диалогов и автоматического реагирования
    на основе эмоционального состояния и содержания текста.
    """
    
    def __init__(self, file_path: str = "emotional_rules.json", config_path: str = None):
        self.file_path = file_path
        self.demo_file_path = "demo_rules.json"
        self.config_service = ConfigService(config_path)
        self.metrics = PerformanceMetrics()
        self.quality_monitor: Dict[str, RulePerformance] = {}
        self.stem_cache: Dict[str, str] = {}
        self.regex_cache: Dict[str, re.Pattern] = {}
        self.outcomes: Dict[str, List] = {}
        self._lock = asyncio.Lock()
        self.rules_data: Dict[str, Any] = {}
        # Правила живут в памяти как объекты Rule. Раньше свойство rules
        # каждый раз собирало новые объекты из словарей, и все изменения
        # (счётчики, история, статус) терялись.
        self._rules: List[Rule] = []
        
        # Система автосохранения
        self._save_task: Optional[asyncio.Task] = None
        self._save_pending = False
        
        # Логирование
        self._logger = setup_logging()
        
        # Pre-compile часто используемые regex patterns
        self._common_patterns = {
            'word_tokenizer': re.compile(r'\b\w+\b', re.UNICODE),
            'russian_endings': [
                (re.compile(r"(ться|тся)$"), 4),
                (re.compile(r"(еться|ется|аться|иться)$"), 5),
                (re.compile(r"(ится|атся)$"), 4),
                (re.compile(r"(ый|ий|ой|ая|яя|ое|ее)$"), 2),
                (re.compile(r"(ом|ем|им|ой|ей)$"), 2),
                (re.compile(r"(ов|ев|ин|ын)$"), 2),
                (re.compile(r"(ть|ти|чь)$"), 2),
                (re.compile(r"(ла|ло|ли|но|ет|ат|ят|ут|ют)$"), 2),
                (re.compile(r"(л|н|т|с|ь)$"), 1)
            ]
        }
        
        # LRU кэш для стемминга
        self.russian_stem = lru_cache(maxsize=10000)(self._russian_stem_impl)

    async def initialize(self):
        """Инициализация движка"""
        self._logger.info("Initializing EmotionalRuleEngine")
        
        try:
            await self.config_service.load_config()
            await self.load_rules()
            
            # Проверка целостности конфигурации
            validation = self.config_service.validate_config()
            if not validation["valid"]:
                self._logger.warning(
                    "Configuration validation warnings",
                    extra={"errors": validation["errors"]}
                )
            
            self._logger.info(
                "Engine initialized successfully",
                extra={
                    "total_rules": len(self.rules),
                    "active_rules": len(self.get_active_rules())
                }
            )
            
        except Exception as e:
            self._logger.error("Failed to initialize engine", exc_info=True)
            raise

    async def load_rules(self):
        """Загрузка правил с fallback на демо данные"""
        # Сначала пробуем загрузить основные правила
        try:
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                data = await f.read()
                self.rules_data = json.loads(data)
                
            self._rules_from_data()
            self._logger.info(f"Loaded {len(self.rules)} rules from {self.file_path}")
            return
            
        except FileNotFoundError:
            self._logger.warning(f"Main rules file {self.file_path} not found, trying demo rules")
            
        except json.JSONDecodeError as e:
            self._logger.error(f"Invalid JSON in main rules: {e}, trying demo rules")
        
        # Если основные правила не загрузились - пробуем демо правила
        try:
            async with aiofiles.open(self.demo_file_path, 'r', encoding='utf-8') as f:
                data = await f.read()
                self.rules_data = json.loads(data)
            self._rules_from_data()
            self._logger.info(f"Demo rules loaded from {self.demo_file_path}")
            
            # Копируем демо правила в основной файл для будущего использования
            await self.save_rules()
            self._logger.info(f"Demo rules copied to {self.file_path}")
            
        except FileNotFoundError:
            self._logger.error(f"Demo rules {self.demo_file_path} also not found")
            raise FileNotFoundError(
                f"Neither main rules ({self.file_path}) nor demo rules ({self.demo_file_path}) found"
            )

    async def schedule_save(self, delay: float = 1.5):
        """
        Планирование отложенного сохранения с debounce
        
        Args:
            delay: Задержка перед сохранением в секундах
        """
        self._save_pending = True
        
        if self._save_task and not self._save_task.done():
            self._save_task.cancel()
        
        self._save_task = asyncio.create_task(self._debounced_save(delay))

    async def _debounced_save(self, delay: float = 1.5):
        """
        Отложенное сохранение с защитой от частых вызовов
        
        Args:
            delay: Задержка перед сохранением в секундах
        """
        try:
            await asyncio.sleep(delay)
            
            if self._save_pending:
                self._save_pending = False
                await self.save_rules()
                self._logger.debug("Rules saved via debounced save")
                
        except asyncio.CancelledError:
            self._logger.debug("Save task cancelled")
        except Exception as e:
            self._logger.error(f"Error in debounced save: {e}")

    async def save_rules(self):
        """Сохранение правил с улучшенной обработкой ошибок"""
        temp_path = self.file_path + '.tmp'
        self._rules_to_data()
        try:
            async with aiofiles.open(temp_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(self.rules_data, indent=2, ensure_ascii=False, default=str))
            
            import os
            os.replace(temp_path, self.file_path)
            self._logger.info(f"Rules successfully saved to {self.file_path}")
            
        except Exception as e:
            self._logger.error(f"Failed to save rules: {e}")
            # Очистка временного файла в случае ошибки
            try:
                import os
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception as cleanup_error:
                self._logger.error(f"Failed to cleanup temp file: {cleanup_error}")
            raise e

    def process_transcript_turn(self, turn: TranscriptTurn) -> DialogTurn:
        """
        Обработка транскрипта с извлечением эмоциональных характеристик
        
        Args:
            turn: Транскрипт реплики
            
        Returns:
            Обработанная реплика с эмоциональным состоянием
        """
        # Используем существующий парсер PAD
        from utils.pad_parser import parse_text_with_pad
        parsed = parse_text_with_pad(turn.text)
        
        return DialogTurn(
            turn_id=turn.turn_id,
            speaker=turn.speaker,
            timestamp=datetime.fromisoformat(turn.timestamp.replace('Z', '+00:00')),
            text=parsed.get("cleanText", ""),
            emotional_state=PADState(
                pleasure=parsed.get("pleasure", 0.0),
                arousal=parsed.get("arousal", 0.0),
                dominance=parsed.get("dominance", 0.0)
            )
        )

    async def check_transcript_rules(
        self, 
        current_turn: TranscriptTurn, 
        dialog_history: List[TranscriptTurn] = None
    ) -> List[Tuple[Rule, float]]:
        """
        Проверка правил для транскрипта
        
        Args:
            current_turn: Текущая реплика
            dialog_history: История диалога
            
        Returns:
            Список активированных правил с уверенностью
        """
        processed_current = self.process_transcript_turn(current_turn)
        processed_history = [
            self.process_transcript_turn(turn) for turn in (dialog_history or [])
        ]
        
        return await self.check_rules(processed_current, processed_history)

    def _russian_stem_impl(self, word: str) -> str:
        """
        Внутренняя реализация стемминга для русского языка (без кэширования)
        
        Args:
            word: Слово для стемминга
            
        Returns:
            Основа слова
        """
        stem = word.lower()
        if len(stem) > 4:
            for pattern, remove_len in self._common_patterns['russian_endings']:
                if pattern.search(stem):
                    stem = stem[:-remove_len]
                    break
        
        return stem

    def get_synonyms(self, word: str) -> Set[str]:
        """
        Получение синонимов для слова
        
        Args:
            word: Исходное слово
            
        Returns:
            Множество синонимов включая исходное слово
        """
        synonyms = self.config_service.get_synonyms_for_word(word)
        return set(s.lower() for s in synonyms)

    def get_word_regex(self, token: str) -> re.Pattern:
        """
        Создание regex с границами слов с кэшированием
        
        Args:
            token: Токен для поиска
            
        Returns:
            Скомпилированное регулярное выражение
        """
        key = f"wb::{token}"
        if key not in self.regex_cache:
            self.regex_cache[key] = re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)
        return self.regex_cache[key]

    def advanced_keyword_match(
        self, 
        text: str, 
        keywords: List[str], 
        not_keywords: List[str] = None
    ) -> Tuple[bool, float]:
        """
        Продвинутое сопоставление ключевых слов с учетом синонимов и отрицаний
        
        Args:
            text: Текст для анализа
            keywords: Список ключевых слов
            not_keywords: Список запрещенных слов
            
        Returns:
            Кортеж (совпадение, уверенность)
        """
        if not keywords or len(keywords) == 0:
            return True, 1.0
            
        text_lower = text.lower()
        score = 0.0
        max_score = 0.0
        
        # Токенизация текста
        words = self._common_patterns['word_tokenizer'].findall(text)
        stemmed_text = ' '.join(self.russian_stem(w) for w in words)
        
        # Проверка отрицательных ключевых слов
        if not_keywords:
            for not_kw in not_keywords:
                not_stem = self.russian_stem(not_kw.lower())
                if self.get_word_regex(not_stem).search(stemmed_text):
                    score -= 1.0
        
        # Проверка основных ключевых слов и синонимов
        for keyword in keywords:
            synonyms = self.get_synonyms(keyword)
            keyword_weight = self.config_service.get_cluster_weight(keyword) or 1.0
            keyword_score = 0.0
            found_any = False
            
            for syn in synonyms:
                syn_stem = self.russian_stem(syn)
                
                # Точное совпадение
                if self.get_word_regex(syn_stem).search(stemmed_text):
                    keyword_score = max(keyword_score, 3.0 * keyword_weight)
                    found_any = True
                # Частичное совпадение
                elif syn_stem in stemmed_text:
                    keyword_score = max(keyword_score, 1.0 * keyword_weight)
                
                # Проверка отрицаний
                neg_words = ['не', 'нет', 'без', 'ничего']
                neg_matched = False
                for nw in neg_words:
                    pattern = re.compile(
                        rf'\b{re.escape(nw)}\s+{re.escape(syn_stem)}\b', 
                        re.IGNORECASE | re.UNICODE
                    )
                    if pattern.search(stemmed_text):
                        neg_matched = True
                        break
                
                if neg_matched:
                    keyword_score = 0.0
                    found_any = False
                    break
            
            if found_any:
                score += keyword_score
                max_score += 3.0 * keyword_weight
        
        confidence = max(0.0, min(1.0, score / max_score)) if max_score > 0 else 0.0
        return confidence > 0, confidence

    def check_contextual_conditions(
        self,
        rule: Rule,
        current_turn: DialogTurn,
        dialog_history: List[DialogTurn]
    ) -> Tuple[bool, float]:
        """
        Проверка контекстных условий правила
        
        Args:
            rule: Проверяемое правило
            current_turn: Текущая реплика
            dialog_history: История диалога
            
        Returns:
            Кортеж (условие выполнено, уверенность)
        """
        trigger = rule.trigger
        confidence = 1.0
        
        # Минимальный номер реплики
        if trigger.min_turn_number is not None:
            if len(dialog_history) < trigger.min_turn_number:
                return False, 0.0
        
        # Требуемый предыдущий говорящий
        if trigger.required_previous_speaker and len(dialog_history) > 0:
            prev_speaker = dialog_history[-1].speaker
            if prev_speaker != trigger.required_previous_speaker:
                confidence *= 0.5
        
        # Минимальная длина текста
        if trigger.min_text_length:
            text = current_turn.text or ""
            if len(text) < trigger.min_text_length:
                penalty = 1.0 - (len(text) / trigger.min_text_length)
                confidence *= max(0.1, 1.0 - penalty)
        
        # Паттерн речи оператора
        if trigger.operator_speech_pattern:
            context_window = trigger.context_window or 3
            window = dialog_history[-context_window:]
            pattern = re.compile(trigger.operator_speech_pattern, re.IGNORECASE)
            
            has_match = any(
                turn.speaker == Speaker.OPERATOR.value and pattern.search(turn.text or "")
                for turn in window
            )
            
            if not has_match:
                confidence *= 0.8
        
        return True, max(0.0, confidence)

    def check_emotion_condition(
        self,
        condition: Dict[str, float],
        actual: PADState
    ) -> Tuple[bool, float]:
        """
        Проверка эмоциональных условий
        
        Args:
            condition: Условия для проверки
            actual: Фактическое эмоциональное состояние
            
        Returns:
            Кортеж (условие выполнено, уверенность)
        """
        if not condition or not actual:
            return True, 1.0
        
        matches = True
        confidence = 1.0
        
        def calculate_penalty(gap: float) -> float:
            """Расчет штрафа за отклонение от условия"""
            return 1.0 - math.exp(-2.0 * gap)
        
        def handle_dimension(dim: str):
            """Обработка одного измерения PAD"""
            nonlocal matches, confidence
            actual_val = max(-1.0, min(1.0, getattr(actual, dim, 0.0)))
            min_key = f"{dim}_min"
            max_key = f"{dim}_max"
            
            if min_key in condition:
                threshold = max(-1.0, min(1.0, condition[min_key]))
                if actual_val < threshold:
                    matches = False
                    gap = (threshold - actual_val) / 2.0
                    penalty = min(0.8, calculate_penalty(gap))
                    confidence *= max(0.4, 1.0 - penalty)
            
            if max_key in condition:
                threshold = max(-1.0, min(1.0, condition[max_key]))
                if actual_val > threshold:
                    matches = False
                    gap = (actual_val - threshold) / 2.0
                    penalty = min(0.8, calculate_penalty(gap))
                    confidence *= max(0.4, 1.0 - penalty)
            
            if dim in condition and min_key not in condition and max_key not in condition:
                threshold = max(-1.0, min(1.0, condition[dim]))
                if dim == "pleasure":
                    if actual_val > threshold:
                        matches = False
                        gap = (actual_val - threshold) / 2.0
                        penalty = min(0.8, calculate_penalty(gap))
                        confidence *= max(0.4, 1.0 - penalty)
                else:
                    if actual_val < threshold:
                        matches = False
                        gap = (threshold - actual_val) / 2.0
                        penalty = min(0.8, calculate_penalty(gap))
                        confidence *= max(0.4, 1.0 - penalty)
        
        for dimension in ["pleasure", "arousal", "dominance"]:
            handle_dimension(dimension)
        
        return matches, max(0.0, confidence)

    def get_emotional_state_dict(self, turn: DialogTurn) -> PADState:
        """
        Получение эмоционального состояния с нормализацией
        
        Args:
            turn: Реплика диалога
            
        Returns:
            Нормализованное эмоциональное состояние
        """
        emotional_state = turn.emotional_state
        if emotional_state is None:
            return PADState(0.0, 0.0, 0.0)
        
        return PADState(
            pleasure=max(-1.0, min(1.0, emotional_state.pleasure)),
            arousal=max(-1.0, min(1.0, emotional_state.arousal)),
            dominance=max(-1.0, min(1.0, emotional_state.dominance))
        )

    def check_rule(
        self,
        rule: Rule,
        current_turn: DialogTurn,
        dialog_history: List[DialogTurn]
    ) -> Tuple[bool, float]:
        """
        Проверка одного правила
        
        Args:
            rule: Проверяемое правило
            current_turn: Текущая реплика
            dialog_history: История диалога
            
        Returns:
            Кортеж (правило активировано, уверенность)
        """
        trigger = rule.trigger
        speaker = current_turn.speaker
        text = current_turn.text or ""
        emotional_state = self.get_emotional_state_dict(current_turn)
        
        total_confidence = 1.0
        # Все условия, которые заданы в правиле, должны выполниться (И).
        # Раньше хватало любого одного (ИЛИ): правило «клиент зол + слово
        # "отмена"» срабатывало на любую реплику со словом «отмена».
        conditions = 0
        
        # Контекстные условия
        context_ok, context_conf = self.check_contextual_conditions(
            rule, current_turn, dialog_history
        )
        if not context_ok:
            return False, 0.0
        total_confidence *= context_conf
        
        client_conditions = bool(
            trigger.client_keywords
            or trigger.client_intents
            or trigger.client_emotion_pre
        )
        if client_conditions and speaker != Speaker.CLIENT.value:
            return False, 0.0
        if trigger.operator_speech_pattern and not client_conditions \
                and speaker != Speaker.OPERATOR.value:
            return False, 0.0

        # Семантический интент клиента
        if trigger.client_intents:
            conditions += 1
            if current_turn.intent not in trigger.client_intents:
                return False, 0.0

        # Ключевые слова клиента
        if trigger.client_keywords:
            conditions += 1
            matched, kw_conf = self.advanced_keyword_match(
                text, trigger.client_keywords, trigger.not_keywords
            )
            if not matched:
                return False, 0.0
            total_confidence *= kw_conf
        
        # Эмоциональное состояние клиента (точка PAD)
        if trigger.client_emotion_pre:
            conditions += 1
            if current_turn.emotional_state is None:
                return False, 0.0  # эмоции нет (тишина/шум) — условие не проверить
            emotion_ok, emotion_conf = self.check_emotion_condition(
                trigger.client_emotion_pre, emotional_state
            )
            if not emotion_ok:
                return False, 0.0
            total_confidence *= emotion_conf
        
        # Паттерн речи оператора (только для правил про реплику оператора)
        if trigger.operator_speech_pattern and speaker == Speaker.OPERATOR.value:
            conditions += 1
            pattern = re.compile(trigger.operator_speech_pattern, re.IGNORECASE)
            if not pattern.search(text):
                return False, 0.0
            total_confidence *= 0.95
        
        total_confidence = max(0.0, min(1.0, total_confidence))
        confidence_threshold = rule.confidence_threshold or 0.5
        
        if conditions > 0 and total_confidence >= confidence_threshold:
            return True, total_confidence
        
        return False, 0.0

    async def _check_single_rule(
        self,
        rule: Rule,
        current_turn: DialogTurn,
        dialog_history: List[DialogTurn]
    ) -> Tuple[Rule, float]:
        """
        Проверка одного правила (для параллельного выполнения)
        
        Args:
            rule: Проверяемое правило
            current_turn: Текущая реплика
            dialog_history: История диалога
            
        Returns:
            Кортеж (правило, уверенность) или (правило, 0.0) если не активировано
        """
        try:
            triggered, confidence = self.check_rule(rule, current_turn, dialog_history)
            return rule, confidence if triggered else 0.0
        except Exception as e:
            self._logger.error(f"Error checking rule {rule.rule_id}: {e}")
            return rule, 0.0

    @_with_lock
    async def check_rules(
        self,
        current_turn: DialogTurn,
        dialog_history: List[DialogTurn] = None,
        parallel: bool = True
    ) -> List[Tuple[Rule, float]]:
        """
        Проверка всех правил с поддержкой параллельной обработки
        
        Args:
            current_turn: Текущая реплика
            dialog_history: История диалога
            parallel: Использовать параллельную обработку
            
        Returns:
            Список активированных правил с уверенностью
        """
        start_time = datetime.now()
        dialog_history = dialog_history or []
        
        active_rules = [r for r in self.rules if r.status != "inactive"]
        self._logger.debug(f"Checking {len(active_rules)} active rules")
        
        if parallel and len(active_rules) > 5:  # Параллельно только для большого количества правил
            # Параллельная проверка
            tasks = [
                self._check_single_rule(rule, current_turn, dialog_history)
                for rule in active_rules
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Фильтрация результатов
            activated_rules = []
            for result in results:
                if isinstance(result, Exception):
                    self._logger.error(f"Rule check failed: {result}")
                    continue
                rule, confidence = result
                if confidence > 0:
                    activated_rules.append((rule, confidence))
        else:
            # Последовательная проверка (для отладки или малого количества правил)
            activated_rules = []
            for rule in active_rules:
                triggered, confidence = self.check_rule(rule, current_turn, dialog_history)
                if triggered:
                    activated_rules.append((rule, confidence))
        
        # Регистрация применений и обновление метрик
        for rule, confidence in activated_rules:
            await self._register_application_unlocked(rule.rule_id, confidence, current_turn)
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        self.update_metrics(processing_time, len(activated_rules))
        
        # Сортировка результатов
        level_rank = {"A": 0, "B": 1, "C": 2}
        activated_rules.sort(key=lambda x: (
            level_rank.get(x[0].level, 1), 
            -x[1]
        ))
        
        self._logger.info(
            f"Rules check completed: {len(activated_rules)} activated "
            f"out of {len(active_rules)} in {processing_time:.2f}ms"
        )
        
        return activated_rules

    def update_metrics(self, processing_time: float, matches: int = 0):
        """
        Обновление метрик производительности
        
        Args:
            processing_time: Время обработки в миллисекундах
            matches: Количество сработавших правил
        """
        self.metrics.rule_checks += 1
        self.metrics.rule_matches += matches
        self.metrics.total_processing_time += processing_time
        self.metrics.avg_processing_time = (
            self.metrics.total_processing_time / self.metrics.rule_checks
        )
        self.metrics.last_processing_time = processing_time

    @_with_lock
    async def register_application(self, rule_id: str, confidence: float, current_turn: DialogTurn):
        await self._register_application_unlocked(rule_id, confidence, current_turn)

    async def _register_application_unlocked(
        self, 
        rule_id: str, 
        confidence: float, 
        current_turn: DialogTurn
    ):
        """
        Регистрация применения правила
        
        Args:
            rule_id: ID правила
            confidence: Уверенность срабатывания
            current_turn: Текущая реплика
        """
        rule = self.find_rule(rule_id)
        if rule:
            rule.total_applications = (rule.total_applications or 0) + 1
            rule.updated_at = datetime.now().isoformat()
            
            history = rule.application_history or []
            history.append(ApplicationHistory(
                timestamp=datetime.now().isoformat(),
                confidence=round(confidence, 3),
                turn_id=current_turn.turn_id or "unknown",
                speaker=current_turn.speaker,
                outcome="pending"
            ))
            
            # Сохраняем только последние 100 записей
            rule.application_history = history[-100:]
            await self.schedule_save()
            
            self._logger.debug(
                f"Application registered for rule {rule_id}",
                extra={"confidence": confidence, "turn_id": current_turn.turn_id}
            )

    @property
    def rules(self) -> List[Rule]:
        """Получение всех правил (одни и те же объекты, изменения сохраняются)"""
        return self._rules
    
    @rules.setter
    def rules(self, value: List[Rule]):
        """Установка правил"""
        self._rules = list(value)

    def _rules_from_data(self):
        """rules_data (как в JSON-файле) -> объекты Rule в памяти"""
        if "emotionalResponseEngine" not in self.rules_data:
            self.rules_data = {"emotionalResponseEngine": {"rules": self.rules_data.get("rules", [])}}
        rules_list = self.rules_data["emotionalResponseEngine"].get("rules", [])
        self._rules = [self._dict_to_rule(d) for d in rules_list]

    def _rules_to_data(self):
        """объекты Rule -> rules_data для записи в файл"""
        self.rules_data.setdefault("emotionalResponseEngine", {})["rules"] = [
            self._rule_to_dict(r) for r in self._rules
        ]

    def _rule_to_dict(self, rule: Rule) -> Dict:
        """
        Конвертация Rule в словарь
        
        Args:
            rule: Объект правила
            
        Returns:
            Словарь с данными правила
        """
        rule_dict = asdict(rule)
        # Конвертируем вложенные объекты
        rule_dict["trigger"] = asdict(rule.trigger)
        rule_dict["suggested_responses"] = [asdict(resp) for resp in rule.suggested_responses]
        rule_dict["application_history"] = [asdict(hist) for hist in (rule.application_history or [])]
        return rule_dict
    
    def _dict_to_rule(self, rule_dict: Dict) -> Rule:
        """
        Конвертация словаря в Rule
        
        Args:
            rule_dict: Словарь с данными правила
            
        Returns:
            Объект правила
        """
        # Конвертируем вложенные структуры
        trigger = Trigger(**rule_dict.get("trigger", {}))
        
        suggested_responses = [
            SuggestedResponse(**resp) for resp in rule_dict.get("suggested_responses", [])
        ]
        
        application_history = []
        for hist in rule_dict.get("application_history", []) or []:
            hist = dict(hist)
            if isinstance(hist.get("emotional_delta"), dict):
                hist["emotional_delta"] = PADState(**hist["emotional_delta"])
            application_history.append(ApplicationHistory(**hist))
        
        return Rule(
            rule_id=rule_dict["rule_id"],
            name=rule_dict["name"],
            description=rule_dict["description"],
            trigger=trigger,
            action=rule_dict["action"],
            suggested_responses=suggested_responses,
            feedback_to_operator=rule_dict["feedback_to_operator"],
            status=rule_dict.get("status", "experimental"),
            level=rule_dict.get("level", "B"),
            confidence_threshold=rule_dict.get("confidence_threshold", 0.5),
            success_count=rule_dict.get("success_count", 0),
            failure_count=rule_dict.get("failure_count", 0),
            neutral_count=rule_dict.get("neutral_count", 0),
            total_applications=rule_dict.get("total_applications", 0),
            threshold=rule_dict.get("threshold", 3),
            downgrade_threshold=rule_dict.get("downgrade_threshold", 2),
            created_at=rule_dict.get("created_at"),
            updated_at=rule_dict.get("updated_at"),
            application_history=application_history
        )
    
    def find_rule(self, rule_id: str) -> Optional[Rule]:
        """
        Поиск правила по ID
        
        Args:
            rule_id: ID правила
            
        Returns:
            Найденное правило или None
        """
        return next((r for r in self.rules if r.rule_id == rule_id), None)
    
    def get_active_rules(self) -> List[Rule]:
        """
        Получение активных правил
        
        Returns:
            Список активных правил
        """
        return [r for r in self.rules if r.status != "inactive"]
    
    @_with_lock
    async def create_rule(self, rule_data: Dict) -> Rule:
        """
        Создание нового правила
        
        Args:
            rule_data: Данные для создания правила
            
        Returns:
            Созданное правило
        """
        rule_id = f"ER-{uuid.uuid4().hex[:6].upper()}"
        
        rule = Rule(
            rule_id=rule_id,
            name=rule_data["name"],
            description=rule_data["description"],
            trigger=Trigger(**rule_data["trigger"]),
            action=rule_data["action"],
            suggested_responses=[
                SuggestedResponse(**resp) for resp in rule_data.get("suggested_responses", [])
            ],
            feedback_to_operator=rule_data.get("feedback_to_operator", "Use suggested responses"),
            level=rule_data.get("level", "B"),
            confidence_threshold=rule_data.get("confidence_threshold", 0.5)
        )
        
        self.rules = self.rules + [rule]
        await self.schedule_save()
        
        self._logger.info(f"Rule created: {rule_id} - {rule.name}")
        return rule
    
    @_with_lock
    async def update_rule(self, rule_id: str, update_data: Dict) -> Optional[Rule]:
        """
        Обновление правила
        
        Args:
            rule_id: ID правила для обновления
            update_data: Данные для обновления
            
        Returns:
            Обновленное правило или None если не найдено
        """
        rule = self.find_rule(rule_id)
        if not rule:
            self._logger.warning(f"Rule not found for update: {rule_id}")
            return None
        
        # Обновление полей правила
        for key, value in update_data.items():
            if key == "trigger" and isinstance(value, dict):
                value = Trigger(**value)
            elif key == "suggested_responses" and value is not None:
                value = [SuggestedResponse(**r) if isinstance(r, dict) else r for r in value]
            if hasattr(rule, key):
                setattr(rule, key, value)
        
        rule.updated_at = datetime.now().isoformat()
        await self.schedule_save()
        
        self._logger.info(f"Rule updated: {rule_id}")
        return rule
    
    @_with_lock
    async def delete_rule(self, rule_id: str) -> bool:
        """
        Удаление правила
        
        Args:
            rule_id: ID правила для удаления
            
        Returns:
            True если правило удалено, False если не найдено
        """
        initial_count = len(self.rules)
        self.rules = [r for r in self.rules if r.rule_id != rule_id]
        
        if len(self.rules) < initial_count:
            await self.schedule_save()
            self._logger.info(f"Rule deleted: {rule_id}")
            return True
        else:
            self._logger.warning(f"Rule not found for deletion: {rule_id}")
            return False

    def adapt_rule_status(self, rule: Rule):
        """
        Адаптивное обновление статуса правила на основе статистики
        
        Args:
            rule: Правило для адаптации
        """
        succ = rule.success_count or 0
        fail = rule.failure_count or 0
        neutral = rule.neutral_count or 0
        total = succ + fail + neutral
        
        if total == 0:
            return  # Недостаточно данных
        
        success_rate = succ / total
        current_status = rule.status
        threshold = rule.threshold or 3
        downgrade_threshold = rule.downgrade_threshold or 2
        
        # Матрица переходов между статусами
        status_transitions = {
            "experimental": {
                "condition": succ >= threshold and success_rate > 0.6,
                "target": "stable",
                "message": f"✓ Rule {rule.rule_id} promoted to stable (success rate: {success_rate:.1%})"
            },
            "stable": {
                "condition": fail >= downgrade_threshold and success_rate < 0.4,
                "target": "experimental", 
                "message": f"⚠️ Rule {rule.rule_id} demoted to experimental (success rate: {success_rate:.1%})"
            },
            "stable_inactive": {
                "condition": fail >= downgrade_threshold * 2 and success_rate < 0.2,
                "target": "inactive",
                "message": f"✗ Rule {rule.rule_id} deactivated (success rate: {success_rate:.1%})"
            }
        }
        
        # Применение переходов
        if current_status == "experimental":
            transition = status_transitions["experimental"]
            if transition["condition"]:
                rule.status = transition["target"]
                self._logger.info(transition["message"])
                
        elif current_status == "stable":
            if status_transitions["stable_inactive"]["condition"]:
                rule.status = status_transitions["stable_inactive"]["target"]
                self._logger.warning(status_transitions["stable_inactive"]["message"])
            elif status_transitions["stable"]["condition"]:
                rule.status = status_transitions["stable"]["target"]
                self._logger.warning(status_transitions["stable"]["message"])

    @_with_lock
    async def register_outcome(
        self,
        rule_id: str,
        outcome: OutcomeType,
        emotional_delta: Optional[PADState] = None,
        turn_id: Optional[str] = None
    ) -> None:
        """
        Регистрация исхода применения правила
        
        Args:
            rule_id: ID правила
            outcome: Исход применения
            emotional_delta: Изменение эмоционального состояния
        """
        rule = self.find_rule(rule_id)
        if not rule:
            self._logger.error(f"Rule {rule_id} not found for outcome registration")
            raise ValueError(f"Rule {rule_id} not found")
        
        # Обновление счетчиков
        if outcome == OutcomeType.SUCCESS:
            rule.success_count = (rule.success_count or 0) + 1
        elif outcome == OutcomeType.FAILURE:
            rule.failure_count = (rule.failure_count or 0) + 1
        else:
            rule.neutral_count = (rule.neutral_count or 0) + 1
        
        # Адаптация статуса
        self.adapt_rule_status(rule)
        
        # Обновление истории применений
        await self.update_application_history(rule, outcome, emotional_delta, turn_id)
        
        # Планирование сохранения
        await self.schedule_save()
        
        self._logger.info(
            f"Outcome registered for rule {rule_id}: {outcome.value} "
            f"(success: {rule.success_count}, failure: {rule.failure_count})"
        )

    async def update_application_history(
        self,
        rule: Rule,
        outcome: OutcomeType,
        emotional_delta: Optional[PADState] = None,
        turn_id: Optional[str] = None
    ):
        """
        Обновление истории применений правила
        
        Args:
            rule: Правило для обновления
            outcome: Исход применения
            emotional_delta: Изменение эмоционального состояния
        """
        for app in rule.application_history or []:
            if app.outcome == 'pending' and (turn_id is None or app.turn_id == turn_id):
                app.outcome = outcome.value
                if emotional_delta:
                    app.emotional_delta = emotional_delta
                break

    async def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики движка
        
        Returns:
            Словарь со статистикой
        """
        total_success = sum(r.success_count or 0 for r in self.rules)
        total_failure = sum(r.failure_count or 0 for r in self.rules)
        total_neutral = sum(r.neutral_count or 0 for r in self.rules)
        total_outcomes = total_success + total_failure + total_neutral
        success_rate = total_success / total_outcomes if total_outcomes > 0 else 0

        by_status: Dict[str, int] = {}
        for r in self.rules:
            status = r.status or 'unknown'
            by_status[status] = by_status.get(status, 0) + 1

        return {
            "total_rules": len(self.rules),
            "active_rules": len(self.get_active_rules()),
            "applications": sum(r.total_applications or 0 for r in self.rules),
            "successes": total_success,
            "failures": total_failure,
            "neutrals": total_neutral,
            "success_rate": success_rate,
            "by_status": by_status,
            "performance_metrics": {
                "rule_checks": self.metrics.rule_checks,
                "rule_matches": self.metrics.rule_matches,
                "match_rate": self.metrics.rule_matches / self.metrics.rule_checks if self.metrics.rule_checks > 0 else 0,
                "avg_processing_time": self.metrics.avg_processing_time,
                "last_processing_time": self.metrics.last_processing_time
            }
        }

    async def get_dashboard_text(self) -> str:
        """
        Генерация текстового дашборда
        
        Returns:
            Текст дашборда
        """
        stats = await self.get_stats()
        lines = [
            f"📊 Emotional Rules Dashboard - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            f"Total rules: {stats['total_rules']}",
            f"Active rules: {stats['active_rules']}",
            f"Total applications: {stats['applications']}",
            f"Success rate: {(stats['success_rate'] * 100):.1f}%",
            f"Rule checks: {stats['performance_metrics']['rule_checks']}",
            f"Avg processing time: {stats['performance_metrics']['avg_processing_time']:.3f}ms",
            "",
            "By status:"
        ]

        for status, count in stats['by_status'].items():
            lines.append(f"  • {status}: {count}")

        lines.append("")
        lines.append("Rule details:")
        lines.append("=" * 60)

        # Сортировка правил по уровню
        sorted_rules = sorted(self.rules, key=lambda x: x.level or 'B')
        
        for rule in sorted_rules:
            total = (rule.success_count or 0) + (rule.failure_count or 0) + (rule.neutral_count or 0)
            rate = (rule.success_count or 0) / total if total > 0 else 0

            status_icon = "🧪" if rule.status == 'experimental' else "✅" if rule.status == 'stable' else "🚫"
            level_icon = "🟢" if rule.level == 'A' else "🟡" if rule.level == 'B' else "🔴"

            lines.append(f"{status_icon}{level_icon} {rule.rule_id}: {rule.name}")
            lines.append(f"   Status: {rule.status}, Level: {rule.level}")
            lines.append(f"   Success rate: {(rate * 100):.1f}% ({(rule.success_count or 0)}✅/{(rule.failure_count or 0)}❌/{(rule.neutral_count or 0)}⚪)")
            lines.append(f"   Confidence threshold: {rule.confidence_threshold or 0.5}")
            lines.append("")

        return "\n".join(lines)

    async def get_synonyms_config(self) -> Dict[str, Any]:
        """
        Получение конфигурации синонимов
        
        Returns:
            Конфигурация синонимов
        """
        return self.config_service.get_synonyms_config()

    async def get_dictionary_health(self) -> Dict[str, Any]:
        """
        Получение информации о состоянии словаря
        
        Returns:
            Информация о словаре
        """
        config = await self.get_synonyms_config()
        
        total_synonyms = sum(len(cluster.get("synonyms", [])) for cluster in config.get("synonymClusters", []))
        total_clusters = len(config.get("synonymClusters", []))
        
        # Статистика по словам
        all_words = set()
        for cluster in config.get("synonymClusters", []):
            all_words.add(cluster.get("coreKeyword", ""))
            all_words.update(cluster.get("synonyms", []))
        
        return {
            "total_clusters": total_clusters,
            "total_synonyms": total_synonyms,
            "total_unique_words": len(all_words),
            "avg_synonyms_per_cluster": total_synonyms / total_clusters if total_clusters > 0 else 0,
            "sample_clusters": [
                {
                    "id": cluster.get("id", "unknown"),
                    "core_keyword": cluster.get("coreKeyword", "unknown"),
                    "synonym_count": len(cluster.get("synonyms", [])),
                    "weight": cluster.get("weight", 1.0)
                }
                for cluster in config.get("synonymClusters", [])[:3]
            ],
            "last_updated": config.get("lastUpdated"),
            "health_status": "healthy" if total_clusters > 5 else "needs_attention"
        }

    @_with_lock
    async def update_rule_keywords(self, rule_id: str, keywords: List[str]) -> Optional[Rule]:
        """
        Массовое обновление ключевых слов правила
        
        Args:
            rule_id: ID правила
            keywords: Новые ключевые слова
            
        Returns:
            Обновленное правило или None если не найдено
        """
        rule = self.find_rule(rule_id)
        if not rule:
            return None

        rule.trigger.client_keywords = keywords
        rule.updated_at = datetime.now().isoformat()

        await self.schedule_save()
        self._logger.info(f"Keywords updated for rule {rule_id}")
        return rule

    def get_rules_by_category(self, category: str) -> List[Rule]:
        """
        Поиск правил по категории
        
        Args:
            category: Категория для поиска
            
        Returns:
            Список правил соответствующих категории
        """
        category_lower = category.lower()
        return [
            rule for rule in self.rules 
            if category_lower in rule.name.lower() or category_lower in rule.description.lower()
        ]

    def export_rules(self, format: str = 'json') -> str:
        """
        Экспорт правил в различных форматах
        
        Args:
            format: Формат экспорта ('json' или 'csv')
            
        Returns:
            Строка с экспортированными данными
        """
        if format == 'csv':
            csv_lines = ['ID,Name,Description,Keywords,Status,Level,SuccessRate']
            for rule in self.rules:
                keywords = ';'.join(rule.trigger.client_keywords or [])
                total = (rule.success_count or 0) + (rule.failure_count or 0) + (rule.neutral_count or 0)
                success_rate = (rule.success_count or 0) / total if total > 0 else 0
                
                csv_lines.append(
                    f'"{rule.rule_id}","{rule.name}","{rule.description}",'
                    f'"{keywords}","{rule.status}","{rule.level}",{success_rate:.2f}'
                )
            return '\n'.join(csv_lines)
        
        # JSON формат по умолчанию
        return json.dumps({
            "rules": [self._rule_to_dict(rule) for rule in self.rules],
            "exported_at": datetime.now().isoformat(),
            "total_rules": len(self.rules)
        }, indent=2, ensure_ascii=False, default=str)

    async def load_demo_rules(self):
        """Принудительная загрузка демо правил (для сброса к исходному состоянию)"""
        try:
            async with aiofiles.open(self.demo_file_path, 'r', encoding='utf-8') as f:
                data = await f.read()
                self.rules_data = json.loads(data)
            self._rules_from_data()
            
            await self.save_rules()
            self._logger.info("Demo rules loaded and saved as main rules")
            
        except FileNotFoundError:
            self._logger.error(f"Demo rules file {self.demo_file_path} not found")
            raise
    
    async def load_demo_synonyms(self):
        """Принудительная загрузка демо синонимов"""
        await self.config_service.load_demo_config()
    
    async def reset_to_demo(self):
        """Полный сброс к демо данным"""
        self._logger.info("Resetting to demo data...")
        await self.load_demo_rules()
        await self.load_demo_synonyms()
        self._logger.info("Reset to demo data completed")

# ==================== УТИЛИТЫ ====================

def escape_re(text: str) -> str:
    """
    Экранирование текста для использования в регулярных выражениях
    
    Args:
        text: Текст для экранирования
        
    Returns:
        Экранированный текст
    """
    return re.escape(text)

def tokenize_unicode(text: str) -> List[str]:
    """
    Токенизация текста с поддержкой Unicode
    
    Args:
        text: Текст для токенизации
        
    Returns:
        Список токенов
    """
    return re.findall(r'\b\w+\b', text, re.UNICODE)

# Константы для границ слов
WB = r'\b'
WE = r'\b'

# ==================== FASTAPI СЕРВИС ====================

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

from contextlib import asynccontextmanager
from intent_service import intent_service

@asynccontextmanager
async def lifespan(_app):
    await engine.initialize()
    await intent_service.start()
    try:
        yield
    finally:
        try:
            if engine._save_pending:
                await engine.save_rules()
        finally:
            await intent_service.stop()

app = FastAPI(
    lifespan=lifespan,
    title="Emotional Rule Engine API",
    description="API для анализа эмоционального состояния в диалогах с использованием PAD значений",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Инициализация движка
# Файлы правил ищем рядом с emr.py, а не в папке, откуда запустили
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
engine = EmotionalRuleEngine(_os.path.join(_HERE, "emotional_rules.json"),
                             _os.path.join(_HERE, "synonyms_config.json"))
engine.demo_file_path = _os.path.join(_HERE, "demo_rules.json")
engine.config_service.demo_config_path = _os.path.join(_HERE, "demo_synonyms.json")

bandit = CallCenterBandit(
    scripts_path=None,  # кандидаты приходят из Rule Engine
    storage_path=_os.path.join(_HERE, "linucb_weights.json"),
    log_path=_os.path.join(_HERE, "mab_history.jsonl"),
)


# Модели запросов/ответов
class PADEmotion(BaseModel):
    pleasure: float = Field(..., ge=-1.0, le=1.0, description="Pleasure значение от -1.0 до 1.0")
    arousal: float = Field(..., ge=-1.0, le=1.0, description="Arousal значение от -1.0 до 1.0")
    dominance: float = Field(..., ge=-1.0, le=1.0, description="Dominance значение от -1.0 до 1.0")

class DialogTurnRequest(BaseModel):
    text: str = Field(..., description="Текст реплики")
    speaker: str = Field(..., description="Говорящий: 'client' или 'operator'")
    timestamp: str = Field(..., description="Временная метка в ISO формате")
    turn_id: Optional[str] = Field(None, description="Идентификатор реплики")
    emotion: PADEmotion = Field(..., description="PAD значения эмоционального состояния")

class AnalysisRequest(BaseModel):
    current_turn: DialogTurnRequest = Field(..., description="Текущая реплика для анализа")
    dialog_history: List[DialogTurnRequest] = Field(default=[], description="История диалога")

class RuleActivation(BaseModel):
    rule_id: str
    name: str
    confidence: float
    suggested_responses: List[Dict[str, str]]
    feedback_to_operator: str
    level: str

class AnalysisResponse(BaseModel):
    turn_id: str
    activated_rules: List[RuleActivation]
    total_activated: int
    emotional_state: PADEmotion

class RuleCreateRequest(BaseModel):
    name: str
    description: str
    trigger: Dict[str, Any]
    action: str
    suggested_responses: List[Dict[str, str]]
    feedback_to_operator: str
    level: str = "B"
    confidence_threshold: float = 0.5

class RuleUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    trigger: Optional[Dict[str, Any]] = None
    action: Optional[str] = None
    suggested_responses: Optional[List[Dict[str, str]]] = None
    feedback_to_operator: Optional[str] = None
    status: Optional[str] = None
    level: Optional[str] = None
    confidence_threshold: Optional[float] = None

class OutcomeRequest(BaseModel):
    outcome: str = Field(..., description="Результат: 'success', 'failure', 'neutral'")
    emotional_delta: Optional[PADEmotion] = None

class KeywordUpdateRequest(BaseModel):
    keywords: List[str] = Field(..., description="Список ключевых слов")

# Эндпоинты API

@app.post("/api/analyze", 
          response_model=Dict[str, Any],
          summary="Анализ диалога с PAD значениями",
          description="Анализ диалогового поворота с предварительно вычисленными PAD значениями")
async def analyze_dialog(request: AnalysisRequest):
    """
    Анализ диалогового поворота с готовыми PAD значениями
    
    - PAD значения должны быть вычислены внешним инструментом
    - Сервис фокусируется только на применении эмоциональных правил
    """
    try:
        # Конвертируем текущий поворот
        current_turn = DialogTurn(
            turn_id=request.current_turn.turn_id or f"turn_{datetime.now().timestamp()}",
            speaker=request.current_turn.speaker,
            text=request.current_turn.text,
            timestamp=datetime.fromisoformat(request.current_turn.timestamp.replace('Z', '+00:00')),
            emotional_state=PADState(
                pleasure=request.current_turn.emotion.pleasure,
                arousal=request.current_turn.emotion.arousal,
                dominance=request.current_turn.emotion.dominance
            )
        )
        
        # Конвертируем историю диалога
        dialog_history = []
        for hist_turn in request.dialog_history:
            dialog_history.append(DialogTurn(
                turn_id=hist_turn.turn_id or f"hist_{len(dialog_history)}",
                speaker=hist_turn.speaker,
                text=hist_turn.text,
                timestamp=datetime.fromisoformat(hist_turn.timestamp.replace('Z', '+00:00')),
                emotional_state=PADState(
                    pleasure=hist_turn.emotion.pleasure,
                    arousal=hist_turn.emotion.arousal,
                    dominance=hist_turn.emotion.dominance
                )
            ))
        
        # Проверяем правила
        current_turn.intent = await intent_service.classify(
            current_turn.text, current_turn.speaker
        )
        activated_rules = await engine.check_rules(current_turn, dialog_history)
        
        # Формируем ответ
        response_data = AnalysisResponse(
            turn_id=current_turn.turn_id,
            activated_rules=[
                RuleActivation(
                    rule_id=rule.rule_id,
                    name=rule.name,
                    confidence=confidence,
                    suggested_responses=[
                        {"text": resp.text, "tone": resp.tone}
                        for resp in rule.suggested_responses
                    ],
                    feedback_to_operator=rule.feedback_to_operator,
                    level=rule.level
                )
                for rule, confidence in activated_rules
            ],
            total_activated=len(activated_rules),
            emotional_state=PADEmotion(
                pleasure=current_turn.emotional_state.pleasure,
                arousal=current_turn.emotional_state.arousal,
                dominance=current_turn.emotional_state.dominance
            )
        )
        
        return {
            "success": True,
            "data": response_data.model_dump()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing dialog: {str(e)}")

@app.get("/api/rules", summary="Получение всех правил")
async def get_rules(active_only: bool = False):
    """
    Получение списка всех правил (или только активных)
    """
    try:
        rules = engine.get_active_rules() if active_only else engine.rules
        
        return {
            "success": True,
            "data": {
                "rules": [
                    {
                        "rule_id": rule.rule_id,
                        "name": rule.name,
                        "description": rule.description,
                        "status": rule.status,
                        "level": rule.level,
                        "confidence_threshold": rule.confidence_threshold,
                        "success_count": rule.success_count,
                        "failure_count": rule.failure_count,
                        "total_applications": rule.total_applications,
                        "trigger": {
                            "client_keywords": rule.trigger.client_keywords,
                            "client_intents": rule.trigger.client_intents,
                            "min_text_length": rule.trigger.min_text_length,
                            "min_turn_number": rule.trigger.min_turn_number
                        }
                    }
                    for rule in rules
                ],
                "total_rules": len(rules)
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching rules: {str(e)}")

@app.get("/api/rules/{rule_id}", summary="Получение правила по ID")
async def get_rule(rule_id: str):
    """
    Получение детальной информации о правиле
    """
    try:
        rule = engine.find_rule(rule_id)
        if not rule:
            raise HTTPException(status_code=404, detail=f"Rule {rule_id} not found")
            
        return {
            "success": True,
            "data": {
                "rule": {
                    "rule_id": rule.rule_id,
                    "name": rule.name,
                    "description": rule.description,
                    "status": rule.status,
                    "level": rule.level,
                    "confidence_threshold": rule.confidence_threshold,
                    "success_count": rule.success_count,
                    "failure_count": rule.failure_count,
                    "neutral_count": rule.neutral_count,
                    "total_applications": rule.total_applications,
                    "trigger": {
                        "client_keywords": rule.trigger.client_keywords,
                        "client_intents": rule.trigger.client_intents,
                        "not_keywords": rule.trigger.not_keywords,
                        "client_emotion_pre": rule.trigger.client_emotion_pre,
                        "min_text_length": rule.trigger.min_text_length,
                        "min_turn_number": rule.trigger.min_turn_number,
                        "required_previous_speaker": rule.trigger.required_previous_speaker,
                        "operator_speech_pattern": rule.trigger.operator_speech_pattern,
                        "context_window": rule.trigger.context_window
                    },
                    "action": rule.action,
                    "suggested_responses": [
                        {
                            "text": resp.text,
                            "tone": resp.tone
                        }
                        for resp in rule.suggested_responses
                    ],
                    "feedback_to_operator": rule.feedback_to_operator,
                    "created_at": rule.created_at,
                    "updated_at": rule.updated_at,
                    "application_history": [
                        {
                            "timestamp": hist.timestamp,
                            "confidence": hist.confidence,
                            "turn_id": hist.turn_id,
                            "speaker": hist.speaker,
                            "outcome": hist.outcome
                        }
                        for hist in rule.application_history[-10:]  # Последние 10 применений
                    ]
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching rule: {str(e)}")

@app.post("/api/rules", summary="Создание нового правила")
async def create_rule(request: RuleCreateRequest):
    """
    Создание нового эмоционального правила
    """
    try:
        rule_data = {
            "name": request.name,
            "description": request.description,
            "trigger": request.trigger,
            "action": request.action,
            "suggested_responses": request.suggested_responses,
            "feedback_to_operator": request.feedback_to_operator,
            "level": request.level,
            "confidence_threshold": request.confidence_threshold
        }
        
        rule = await engine.create_rule(rule_data)
        
        return {
            "success": True,
            "data": {
                "rule_id": rule.rule_id,
                "message": f"Rule '{rule.name}' created successfully"
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating rule: {str(e)}")

@app.put("/api/rules/{rule_id}", summary="Обновление правила")
async def update_rule(rule_id: str, request: RuleUpdateRequest):
    """
    Обновление существующего правила
    """
    try:
        update_data = {k: v for k, v in request.model_dump().items() if v is not None}
        
        rule = await engine.update_rule(rule_id, update_data)
        if not rule:
            raise HTTPException(status_code=404, detail=f"Rule {rule_id} not found")
            
        return {
            "success": True,
            "data": {
                "rule_id": rule.rule_id,
                "message": f"Rule '{rule.name}' updated successfully"
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating rule: {str(e)}")

@app.put("/api/rules/{rule_id}/keywords", summary="Обновление ключевых слов правила")
async def update_rule_keywords(rule_id: str, request: KeywordUpdateRequest):
    """
    Массовое обновление ключевых слов правила
    """
    try:
        rule = await engine.update_rule_keywords(rule_id, request.keywords)
        if not rule:
            raise HTTPException(status_code=404, detail=f"Rule {rule_id} not found")
            
        return {
            "success": True,
            "data": {
                "rule_id": rule.rule_id,
                "keywords": rule.trigger.client_keywords,
                "message": f"Keywords updated for rule '{rule.name}'"
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating keywords: {str(e)}")

@app.delete("/api/rules/{rule_id}", summary="Удаление правила")
async def delete_rule(rule_id: str):
    """
    Удаление правила по ID
    """
    try:
        success = await engine.delete_rule(rule_id)
        if not success:
            raise HTTPException(status_code=404, detail=f"Rule {rule_id} not found")
            
        return {
            "success": True,
            "data": {
                "message": f"Rule {rule_id} deleted successfully"
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting rule: {str(e)}")

@app.post("/api/rules/{rule_id}/outcome", summary="Регистрация исхода применения правила")
async def register_outcome(rule_id: str, request: OutcomeRequest):
    """
    Регистрация результата применения правила (успех/неудача/нейтрально)
    """
    try:
        outcome_enum = OutcomeType(request.outcome)
        emotional_delta = PADState(**request.emotional_delta.model_dump()) if request.emotional_delta else None
        
        await engine.register_outcome(rule_id, outcome_enum, emotional_delta)
        
        return {
            "success": True,
            "data": {
                "message": f"Outcome '{request.outcome}' registered for rule {rule_id}"
            }
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid outcome value: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error registering outcome: {str(e)}")

@app.get("/api/stats", summary="Получение статистики движка")
async def get_stats():
    """
    Получение общей статистики по движку и правилам
    """
    try:
        stats = await engine.get_stats()
        
        return {
            "success": True,
            "data": stats
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching stats: {str(e)}")

@app.get("/api/dashboard", summary="Текстовый дашборд")
async def get_dashboard():
    """
    Получение текстового дашборда с информацией о правилах
    """
    try:
        dashboard_text = await engine.get_dashboard_text()
        
        return {
            "success": True,
            "data": {
                "dashboard": dashboard_text
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating dashboard: {str(e)}")

@app.get("/api/dictionary/health", summary="Состояние словаря синонимов")
async def get_dictionary_health():
    """
    Получение информации о состоянии словаря синонимов
    """
    try:
        health = await engine.get_dictionary_health()
        
        return {
            "success": True,
            "data": health
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching dictionary health: {str(e)}")

@app.post("/api/reset-demo", summary="Сброс к демо данным")
async def reset_demo(background_tasks: BackgroundTasks):
    """
    Сброс всех данных к демонстрационным (пересоздание правил и синонимов)
    """
    try:
        # Выполняем в фоне, т.к. операция может занять время
        background_tasks.add_task(engine.reset_to_demo)
        
        return {
            "success": True,
            "data": {
                "message": "Reset to demo data started in background"
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error resetting to demo: {str(e)}")

@app.get("/api/health", summary="Проверка здоровья сервиса")
async def health_check():
    """
    Проверка работоспособности сервиса
    """
    try:
        stats = await engine.get_stats()
        
        return {
            "success": True,
            "data": {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "rules_loaded": stats["total_rules"],
                "engine_initialized": True
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")

# ==================== ПРИЁМ «ФРАЗА + PAD» ОТ КЛИЕНТА ====================
# Общий формат данных между частями (версия 1). Описание: plan_sborki.md.
# Клиент шлёт одну фразу = одну реплику с координатами PAD. Историю звонка
# сервер хранит сам, клиенту её присылать не нужно.

SPEAKER_ALIASES = {"client": "client", "remote": "client",
                   "operator": "operator", "mic": "operator"}
HISTORY_TURNS = 20        # сколько последних реплик звонка помнить
STATE_PHRASES = 3         # сглаженное состояние клиента = по стольким фразам
OUTCOME_DELTA_P = 0.10    # на сколько должна измениться приятность клиента
AUTO_MATCH = 0.5          # доля слов подсказки, которые оператор должен произнести
HINT_TTL_PHRASES = 2      # через сколько фраз оператора без совпадения подсказки гаснут
STOP_WORDS = {"что", "как", "это", "вот", "так", "все", "всё", "или", "для", "его", "она", "они",
              "вас", "вам", "мне", "меня", "уже", "еще", "ещё", "был", "есть", "the"}


class PAD(BaseModel):
    P: float = Field(..., ge=-1.0, le=1.0, description="приятность")
    A: float = Field(..., ge=-1.0, le=1.0, description="возбуждение")
    D: float = Field(..., ge=-1.0, le=1.0, description="контроль")


class PhraseIn(BaseModel):
    call_id: str = Field("default", description="Идентификатор звонка")
    speaker: str = Field(..., description="client/operator (или REMOTE/MIC)")
    start: float = Field(0.0, description="Начало фразы, с от начала звонка")
    end: float = Field(0.0, description="Конец фразы, с от начала звонка")
    text: str
    pad: Optional[PAD] = Field(None, description="Точка PAD фразы; null — тишина/шум")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Доверие к PAD, 0..1")
    intent: Optional[str] = Field(None, description="Внешний интент; сервер вычисляет собственный")
    extra: Dict[str, Any] = Field(default_factory=dict,
                                  description="Всё остальное (эмоции WavLM, просодия) — только в лог")


class HintUsedIn(BaseModel):
    call_id: str = "default"
    hint_id: str


class CallState:
    def __init__(self):
        self.turns: List[DialogTurn] = []
        self.client_pads: List[Tuple[PADState, float]] = []   # (pad, confidence)
        self.hints: Dict[str, Dict[str, Any]] = {}             # hint_id -> подсказка
        self.waiting: List[Dict[str, Any]] = []               # использованные, ждут реакции клиента
        self.last: Optional[Dict[str, Any]] = None             # последний ответ с подсказками (для экрана)
        self.feed: List[Dict[str, Any]] = []                   # последние фразы обоих (для экрана)
        self.active: List[Dict[str, Any]] = []                 # подсказки, которые ещё можно сказать
        self.op_text = ""                                      # что оператор сказал после их выдачи
        self.op_phrases = 0
        self.log: List[Dict[str, Any]] = []                    # все ответы сервера за звонок (итоговый лог)
        self.started = datetime.now().isoformat(timespec="seconds")
        self.n = 0


calls: Dict[str, CallState] = {}


def client_state(call: CallState) -> Optional[Dict[str, float]]:
    """Сглаженное состояние клиента: среднее PAD последних фраз с весом confidence."""
    items = call.client_pads[-STATE_PHRASES:]
    w = sum(c for _, c in items)
    if w <= 0:
        return None
    return {
        "P": round(sum(p.pleasure * c for p, c in items) / w, 3),
        "A": round(sum(p.arousal * c for p, c in items) / w, 3),
        "D": round(sum(p.dominance * c for p, c in items) / w, 3),
        "confidence": round(w / len(items), 3),
    }


def rank_hints(
    hints: List[Dict[str, Any]],
    state: Optional[Dict[str, float]],
    intent: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not hints:
        return []
    rec = bandit.recommend(
        intent=intent,
        pad=state,  # state уже плоский словарь {"P", "A", "D", "confidence"} или None
        confidence=(state or {}).get("confidence", 0.0),
        candidate_scripts=[h["script_id"] for h in hints],
        top_k=len(hints),
    )
    by_sid = {h["script_id"]: h for h in hints}
    ranked = []
    for item in rec["recommendations"]:
        h = by_sid.get(item["script_id"])
        if h is None:
            continue
        h["decision_id"] = rec["decision_id"]
        h["mab_score"] = item["predicted_reward"]
        h["mab_ucb"] = item["ucb_score"]
        h["mab_slot"] = item["slot_type"]
        h["mab_pulls"] = item["pulls"]
        ranked.append(h)
    return ranked

async def settle_outcomes(call: CallState, pad: PADState, conf: float):
    """Реакция клиента на использованную подсказку = изменение его приятности (P)."""
    if conf <= 0:
        return
    for item in call.waiting:
        before = item["pad_before"]
        dP = pad.pleasure - before["P"]
        if dP >= OUTCOME_DELTA_P:
            outcome = OutcomeType.SUCCESS
        elif dP <= -OUTCOME_DELTA_P:
            outcome = OutcomeType.FAILURE
        else:
            outcome = OutcomeType.NEUTRAL
        delta = PADState(round(dP, 3), round(pad.arousal - before["A"], 3),
                         round(pad.dominance - before["D"], 3))
        try:
            await engine.register_outcome(item["rule_id"], outcome, delta, item["turn_id"])
        except ValueError:
            pass
        item["hint"]["outcome"] = {"result": outcome.value, "delta": asdict(delta)}
        h = item["hint"]
        if h.get("decision_id") and h.get("script_id"):
            try:
                fb = bandit.feedback(
                    decision_id=h["decision_id"],
                    chosen_script=h["script_id"],
                    after_pad=(pad.pleasure, pad.arousal, pad.dominance),
                    after_confidence=conf,
                    outcome=None,
                )
                h["outcome"]["mab"] = {
                    "reward": fb["reward"],
                    "updated": fb["updated"],
                    "new_score": fb["updated_prediction"],
                }
            except KeyError:
                pass
    call.waiting = []


def _content_stems(text: str) -> Set[str]:
    words = re.findall(r"\w+", (text or "").lower().replace("ё", "е"))
    return {engine.russian_stem(w) for w in words if len(w) >= 3 and w not in STOP_WORDS}


def hint_similarity(hint_text: str, said: str) -> float:
    """Какая доля значимых слов подсказки есть в словах оператора (по основам слов).
    Грубо: перефраз не поймает. Потом можно заменить на сравнение по смыслу (модель Олега)."""
    h = _content_stems(hint_text)
    if not h:
        return 0.0
    return len(h & _content_stems(said)) / len(h)


def mark_used(call: CallState, h: Dict[str, Any], auto: bool, similarity: Optional[float] = None) -> bool:
    if h.get("status") == "used":
        return True
    state = client_state(call)
    h["status"] = "used"
    h["auto"] = auto
    if similarity is not None:
        h["similarity"] = round(similarity, 2)
    if state is None:
        return False  # состояние клиента неизвестно — реакцию не оценить
    call.waiting.append({"rule_id": h["rule_id"], "turn_id": h["turn_id"], "pad_before": state, "hint": h})
    return True


def expire_active(call: CallState):
    for h in call.active:
        if h.get("status") == "active":
            h["status"] = "expired"
    call.active = []
    call.op_text = ""
    call.op_phrases = 0


def check_operator_said(call: CallState, text: str):
    """Сказал ли оператор одну из активных подсказок. Совпала — засчитываем, остальные гасим.
    Не совпала за HINT_TTL_PHRASES фраз — гасим все."""
    if not call.active:
        return
    call.op_text = (call.op_text + " " + text).strip()
    call.op_phrases += 1
    best, best_sim = None, 0.0
    for h in call.active:
        sim = hint_similarity(h["text"], call.op_text)
        h["similarity"] = round(sim, 2)
        if sim > best_sim:
            best, best_sim = h, sim
    if best is not None and best_sim >= AUTO_MATCH:
        mark_used(call, best, auto=True, similarity=best_sim)
        expire_active(call)
    elif call.op_phrases >= HINT_TTL_PHRASES:
        expire_active(call)


@app.post("/api/phrase", summary="Фраза + PAD от клиента → подсказки оператору")
async def phrase(req: PhraseIn):
    speaker = SPEAKER_ALIASES.get(req.speaker.strip().lower())
    if speaker is None:
        raise HTTPException(status_code=422, detail=f"Неизвестный speaker: {req.speaker}")
    intent = await intent_service.classify(req.text, speaker)
    call = calls.setdefault(req.call_id, CallState())
    call.n += 1
    turn_id = f"{req.call_id}-{call.n}"

    pad = None
    if req.pad is not None and req.confidence > 0:
        pad = PADState(req.pad.P, req.pad.A, req.pad.D)
    turn = DialogTurn(turn_id=turn_id, speaker=speaker, text=req.text,
                      timestamp=datetime.now(), emotional_state=pad,
                      intent=intent)

    if speaker == "client" and pad is not None:
        call.client_pads.append((pad, req.confidence))
        await settle_outcomes(call, pad, req.confidence)

    if speaker == "operator":
        check_operator_said(call, req.text)

    activated = await engine.check_rules(turn, call.turns[-HISTORY_TURNS:])
    call.turns.append(turn)
    call.turns = call.turns[-HISTORY_TURNS:]

    hints = []
    for rule, conf in activated:
        for k, resp in enumerate(rule.suggested_responses):
            hid = f"{turn_id}-{rule.rule_id}-{k}"
            h = {"hint_id": hid,
                 "script_id": f"{rule.rule_id}:{k}",  # <-- 1. добавили стабильный ID без turn_id
                 "turn_id": turn_id, "rule_id": rule.rule_id, "rule_name": rule.name,
                 "text": resp.text, "tone": resp.tone, "score": round(conf, 3),
                 "level": rule.level, "advice": rule.feedback_to_operator, "status": "active"}
            call.hints[hid] = h
            hints.append(h)
    state = client_state(call)
    out = {"call_id": req.call_id, "turn_id": turn_id, "speaker": speaker,
           "text": req.text, "start": req.start, "end": req.end,
           "intent": intent,
           "client_state": state,
           "hints": rank_hints(hints, state, intent=intent)}
    if hints:
        expire_active(call)          # старые несказанные подсказки гаснут
        call.active = list(out["hints"])
        call.last = out
    call.feed.append({"turn_id": turn_id, "speaker": speaker, "start": req.start, "text": req.text,
                      "pad": req.pad.model_dump() if pad is not None else None,
                      "hints": len(hints)})
    call.feed = call.feed[-8:]
    call.log.append({**out, "pad": req.pad.model_dump() if req.pad is not None else None,
                     "confidence": req.confidence, "extra": req.extra})
    return out


@app.post("/api/hint-used", summary="Оператор использовал подсказку")
async def hint_used(req: HintUsedIn):
    call = calls.get(req.call_id)
    if call is None or req.hint_id not in call.hints:
        raise HTTPException(status_code=404, detail="Нет такой подсказки в этом звонке")
    h = call.hints[req.hint_id]
    ok = mark_used(call, h, auto=False)
    if h in call.active:
        expire_active(call)
    if not ok:
        return {"success": True, "note": "Состояние клиента неизвестно, реакцию не оценить"}
    return {"success": True}


@app.get("/api/calls/{call_id}/last", summary="Последние подсказки звонка (для экрана)")
async def call_last(call_id: str):
    call = calls.get(call_id)
    if call is None:
        return {"call_id": call_id, "last": None, "feed": [], "client_state": None}
    return {"call_id": call_id, "last": call.last, "feed": call.feed,
            "client_state": client_state(call)}


# Куда писать итоговые логи звонков. По умолчанию logs/calls в корне проекта
# (на уровень выше папки server). Меняется флагом --logs.
LOG_DIR = _os.path.join(_os.path.dirname(_HERE), "logs", "calls")


def save_call_log(call_id: str, call: CallState) -> str:
    """Итоговый лог звонка: все фразы, подсказки с итоговым статусом (сказана/погасла)
    и реакция клиента. Пишется в LOG_DIR/<call_id>.json."""
    import os
    folder = LOG_DIR
    os.makedirs(folder, exist_ok=True)
    safe = re.sub(r"[^\w.-]", "_", call_id)
    path = os.path.join(folder, f"{safe}.json")
    used = [h for h in call.hints.values() if h.get("status") == "used"]
    data = {
        "call_id": call_id, "started": call.started,
        "ended": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "phrases": len(call.log),
            "client_phrases": sum(1 for x in call.log if x["speaker"] == "client"),
            "hints_shown": len(call.hints),
            "hints_used": len(used),
            "hints_used_auto": sum(1 for h in used if h.get("auto")),
            "outcomes": {k: sum(1 for h in used if (h.get("outcome") or {}).get("result") == k)
                         for k in ("success", "neutral", "failure")},
        },
        "turns": call.log,   # подсказки внутри — с итоговыми status / similarity / outcome
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


@app.post("/api/calls/{call_id}/end", summary="Звонок закончен: забыть историю")
async def call_end(call_id: str):
    call = calls.pop(call_id, None)
    path = save_call_log(call_id, call) if call else None
    if engine._save_pending:
        await engine.save_rules()
    return {"success": True, "log": path}


@app.get("/api/calls", summary="Идущие звонки")
async def list_calls():
    return {"calls": list(calls.keys())}


@app.get("/ui", summary="Экран оператора")
async def operator_ui():
    from fastapi.responses import HTMLResponse
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "operator_screen.html")
    with open(path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


def _log_folder() -> str:
    import os
    return LOG_DIR


@app.get("/api/logs", summary="Список итоговых логов звонков")
async def list_logs():
    import os
    folder = _log_folder()
    items = []
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    d = json.load(f)
                items.append({"name": name[:-5], "call_id": d.get("call_id"), "ended": d.get("ended"),
                              "summary": d.get("summary")})
            except Exception:
                items.append({"name": name[:-5], "error": "не читается"})
    items.sort(key=lambda x: x.get("ended") or "", reverse=True)
    return {"logs": items}


@app.get("/api/logs/{name}", summary="Один итоговый лог звонка")
async def get_log(name: str):
    import os
    if not re.fullmatch(r"[\w.-]+", name):
        raise HTTPException(status_code=400, detail="Плохое имя")
    path = os.path.join(_log_folder(), name + ".json")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Нет такого лога")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/logs", summary="Страница с логами звонков")
async def logs_page():
    from fastapi.responses import HTMLResponse
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs_screen.html")
    with open(path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


WHISPER_ADDR = ("127.0.0.1", 9090)


@app.get("/api/services", summary="Работают ли сервер подсказок и сервер распознавания речи")
async def services():
    import socket
    try:
        with socket.create_connection(WHISPER_ADDR, timeout=0.5):
            whisper = True
    except OSError:
        whisper = False
    return {"hints": True, "whisper": whisper, "whisper_addr": f"{WHISPER_ADDR[0]}:{WHISPER_ADDR[1]}"}


@app.get("/", summary="Главная страница")
async def home_page():
    from fastapi.responses import HTMLResponse
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "home_screen.html")
    with open(path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


if __name__ == "__main__":
    import uvicorn
    import argparse
    ap = argparse.ArgumentParser(description="Emotional Rule Engine (сервер подсказок)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--whisper", default="127.0.0.1:9090",
                    help="где искать сервер распознавания речи (для плашки на главной)")
    ap.add_argument("--access-log", action="store_true", help="печатать каждый запрос к серверу")
    ap.add_argument("--logs", default=None, help="папка для итоговых логов звонков (по умолчанию logs/calls)")
    a = ap.parse_args()
    if a.logs:
        LOG_DIR = _os.path.abspath(a.logs)
    _h, _p = a.whisper.rsplit(":", 1)
    WHISPER_ADDR = (_h, int(_p))
    # Строки «GET /api/... 200 OK» от открытых страниц сыплются каждые полсекунды
    # и забивают окно. По умолчанию выключены, включить: --access-log
    uvicorn.run(app, host=a.host, port=a.port, access_log=a.access_log)