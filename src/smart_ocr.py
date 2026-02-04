#!/usr/bin/env python3
"""
Smart OCR — Интеллектуальная система распознавания российских документов.

Объединяет все улучшения:
- Улучшенная предобработка (бинаризация, deskew, шумоподавление)
- Постобработка с валидацией форматов
- Исправление смешения алфавитов
- Ensemble OCR (EasyOCR + PaddleOCR + внутренняя модель)
- Улучшенная детекция полей
- Аугментация для обучения

Использование:
    python smart_ocr.py image.jpg
    python smart_ocr.py image.jpg --ensemble
    python smart_ocr.py image.jpg --output result.json
    python smart_ocr.py image.jpg --monitor-network  # Мониторинг сетевых запросов
"""

import cv2
import numpy as np
import json
import sys
import time
import re
import random
import difflib
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime

# Подавляем предупреждения
warnings.filterwarnings("ignore", message=".*pin_memory.*")  # PyTorch MPS
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*ccache.*")  # PaddleOCR ccache
warnings.filterwarnings("ignore", message=".*Model files already exist.*")  # PaddleOCR cache

# Подавляем вывод PaddleOCR
import os
os.environ["PADDLEOCR_LOG_LEVEL"] = "ERROR"
os.environ["FLAGS_log_level"] = "3"  # Paddle logging level


# ============================================================================
# МОНИТОРИНГ СЕТЕВЫХ ЗАПРОСОВ (для безопасности)
# ============================================================================

class NetworkMonitor:
    """
    Мониторинг и блокировка сетевых запросов.
    Гарантирует, что персональные данные не отправляются на внешние серверы.
    """
    
    _instance = None
    _enabled = False
    _requests_log = []
    _block_all = False
    
    @classmethod
    def enable(cls, block_all: bool = False, verbose: bool = True):
        """
        Включает мониторинг сетевых запросов.
        
        Args:
            block_all: если True, блокирует ВСЕ исходящие запросы
            verbose: выводить информацию о запросах
        """
        cls._enabled = True
        cls._block_all = block_all
        cls._requests_log = []
        
        if verbose:
            print("\n" + "=" * 60)
            print("  МОНИТОРИНГ СЕТЕВЫХ ЗАПРОСОВ ВКЛЮЧЁН")
            if block_all:
                print("  РЕЖИМ: Блокировка всех исходящих запросов")
            else:
                print("  РЕЖИМ: Логирование запросов")
            print("=" * 60 + "\n")
        
        # Патчим urllib3 (используется requests, easyocr, paddleocr)
        cls._patch_urllib3()
        
        # Патчим socket напрямую (самый низкий уровень)
        cls._patch_socket()
        
        # Включаем логирование HTTP
        import logging
        logging.getLogger("urllib3").setLevel(logging.DEBUG)
        logging.getLogger("requests").setLevel(logging.DEBUG)
    
    @classmethod
    def _patch_urllib3(cls):
        """Патчим urllib3 для перехвата запросов"""
        try:
            import urllib3
            original_urlopen = urllib3.HTTPConnectionPool.urlopen
            
            def patched_urlopen(self, method, url, *args, **kwargs):
                full_url = f"{self.scheme}://{self.host}:{self.port}{url}"
                cls._log_request(method, full_url, "urllib3")
                
                if cls._block_all:
                    raise ConnectionError(f"[NetworkMonitor] Заблокирован запрос: {method} {full_url}")
                
                return original_urlopen(self, method, url, *args, **kwargs)
            
            urllib3.HTTPConnectionPool.urlopen = patched_urlopen
        except Exception as e:
            print(f"[NetworkMonitor] Не удалось пропатчить urllib3: {e}")
    
    @classmethod
    def _patch_socket(cls):
        """Патчим socket для перехвата всех соединений"""
        try:
            import socket
            original_connect = socket.socket.connect
            
            def patched_connect(self, address):
                host, port = address if isinstance(address, tuple) else (address, 0)
                cls._log_request("CONNECT", f"{host}:{port}", "socket")
                
                if cls._block_all:
                    raise ConnectionError(f"[NetworkMonitor] Заблокировано соединение: {host}:{port}")
                
                return original_connect(self, address)
            
            socket.socket.connect = patched_connect
        except Exception as e:
            print(f"[NetworkMonitor] Не удалось пропатчить socket: {e}")
    
    @classmethod
    def _log_request(cls, method: str, url: str, source: str):
        """Логирует запрос"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        entry = {
            "time": timestamp,
            "method": method,
            "url": url,
            "source": source
        }
        cls._requests_log.append(entry)
        
        # Выводим в консоль
        print(f"[NET {timestamp}] {source}: {method} {url}")
    
    @classmethod
    def get_log(cls) -> List[Dict]:
        """Возвращает лог всех запросов"""
        return cls._requests_log.copy()
    
    @classmethod
    def print_summary(cls):
        """Выводит сводку по запросам"""
        print("\n" + "=" * 60)
        print("  СВОДКА СЕТЕВЫХ ЗАПРОСОВ")
        print("=" * 60)
        
        if not cls._requests_log:
            print("  ✓ Сетевых запросов НЕ БЫЛО")
        else:
            print(f"  Всего запросов: {len(cls._requests_log)}")
            print("\n  Детали:")
            for entry in cls._requests_log:
                print(f"    [{entry['time']}] {entry['source']}: {entry['method']} {entry['url']}")
        
        print("=" * 60 + "\n")
    
    @classmethod
    def is_safe(cls) -> bool:
        """Проверяет, были ли подозрительные запросы"""
        suspicious_domains = [
            'googleapis.com', 'google.com', 'baidu.com', 
            'paddlepaddle.org', 'paddle', 'huggingface',
            'amazonaws.com', 's3.', 'cloudfront'
        ]
        
        for entry in cls._requests_log:
            url = entry['url'].lower()
            for domain in suspicious_domains:
                if domain in url:
                    return False
        return True
    
    @classmethod
    def test_monitoring(cls):
        """
        ТЕСТОВАЯ ФУНКЦИЯ — проверяет работу мониторинга.
        Делает тестовый запрос к httpbin.org (безопасный тестовый сервер).
        УДАЛИТЬ ПОСЛЕ ТЕСТИРОВАНИЯ!
        """
        print("\n" + "=" * 60)
        print("  ТЕСТ МОНИТОРИНГА СЕТИ")
        print("=" * 60)
        
        try:
            import urllib.request
            print("  Отправляем тестовый запрос к httpbin.org...")
            
            # Простой GET запрос (не отправляет никаких данных)
            req = urllib.request.Request(
                'https://httpbin.org/get',
                headers={'User-Agent': 'NetworkMonitor-Test'}
            )
            
            try:
                response = urllib.request.urlopen(req, timeout=5)
                print(f"  Ответ получен: {response.status}")
            except Exception as e:
                print(f"  Запрос заблокирован или ошибка: {e}")
            
        except Exception as e:
            print(f"  Ошибка теста: {e}")
        
        print("=" * 60 + "\n")


# ============================================================================
# ЧАСТЬ 1: УЛУЧШЕННАЯ ПРЕДОБРАБОТКА
# ============================================================================

class EnhancedPreprocessing:
    """Улучшенная предобработка изображений перед OCR"""
    
    def __init__(self,
                 use_binarization: bool = True,
                 use_deskew: bool = True,
                 use_denoising: bool = True,
                 use_contrast_enhancement: bool = True):
        self.use_binarization = use_binarization
        self.use_deskew = use_deskew
        self.use_denoising = use_denoising
        self.use_contrast_enhancement = use_contrast_enhancement
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """Полный pipeline предобработки"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        if self.use_contrast_enhancement:
            gray = self._enhance_contrast(gray)
        
        if self.use_denoising:
            gray = self._denoise(gray)
        
        if self.use_binarization:
            gray = self._binarize(gray)
        
        if self.use_deskew:
            gray = self._deskew(gray)
        
        return gray

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Улучшение контраста с помощью CLAHE"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Шумоподавление"""
        return cv2.fastNlMeansDenoising(image, None, h=10, 
                                         templateWindowSize=7, searchWindowSize=21)
    
    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """Адаптивная бинаризация"""
        return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)
    
    def _deskew(self, image: np.ndarray, max_angle: float = 5.0) -> np.ndarray:
        """Исправление небольшого наклона текста"""
        coords = np.column_stack(np.where(image < 128))
        if len(coords) < 100:
            return image
        
        try:
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            
            if angle < -45:
                angle = 90 + angle
            elif angle > 45:
                angle = angle - 90
            
            if abs(angle) > 0.5 and abs(angle) < max_angle:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            pass
        
        return image


# ============================================================================
# ЧАСТЬ 2: ПОСТОБРАБОТКА И ВАЛИДАЦИЯ
# ============================================================================

class AlphabetCorrector:
    """Исправление смешения кириллицы и латиницы"""
    
    LAT_TO_CYR = {
        'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н',
        'K': 'К', 'M': 'М', 'O': 'О', 'P': 'Р', 'T': 'Т',
        'X': 'Х', 'Y': 'У', 'a': 'а', 'c': 'с', 'e': 'е',
        'o': 'о', 'p': 'р', 'x': 'х', 'y': 'у',
    }
    
    CYR_TO_LAT = {v: k for k, v in LAT_TO_CYR.items()}
    
    DIGIT_TO_CYR = {'0': 'О', '3': 'З', '6': 'Б', '8': 'В'}
    DIGIT_TO_LAT = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}
    CYR_TO_DIGIT = {v: k for k, v in DIGIT_TO_CYR.items()}
    LAT_TO_DIGIT = {v: k for k, v in DIGIT_TO_LAT.items()}
    
    @classmethod
    def to_cyrillic(cls, text: str) -> str:
        return ''.join(cls.LAT_TO_CYR.get(c, c) for c in text)
    
    @classmethod
    def to_latin(cls, text: str) -> str:
        return ''.join(cls.CYR_TO_LAT.get(c, c) for c in text)
    
    @classmethod
    def fix_digits_in_text(cls, text: str, lang: str = 'rus') -> str:
        mapping = cls.DIGIT_TO_CYR if lang == 'rus' else cls.DIGIT_TO_LAT
        return ''.join(mapping.get(c, c) for c in text)
    
    @classmethod
    def fix_letters_in_numbers(cls, text: str) -> str:
        mapping = {**cls.CYR_TO_DIGIT, **cls.LAT_TO_DIGIT}
        return ''.join(mapping.get(c, c) for c in text)


class FormatValidator:
    """Валидация и исправление форматов полей документов"""
    
    @staticmethod
    def validate_date(date_str: str) -> str:
        """Валидация даты DD.MM.YYYY"""
        if not date_str:
            return date_str
        
        # Убираем ВСЕ лишние символы кроме цифр и точек
        # Сначала заменяем разделители на точки
        cleaned = date_str.replace('-', '.').replace('/', '.').replace(',', '.')
        # Убираем пробелы, подчёркивания и прочий мусор
        cleaned = ''.join(c for c in cleaned if c.isdigit() or c == '.')
        # Исправляем буквы на цифры
        cleaned = AlphabetCorrector.fix_letters_in_numbers(cleaned)
        
        # Убираем двойные точки и точки в начале/конце
        while '..' in cleaned:
            cleaned = cleaned.replace('..', '.')
        cleaned = cleaned.strip('.')
        
        parts = cleaned.split('.')
        
        if len(parts) == 3:
            day = ''.join(c for c in parts[0] if c.isdigit())
            month = ''.join(c for c in parts[1] if c.isdigit())
            year = ''.join(c for c in parts[2] if c.isdigit())
            
            # Валидация
            try:
                if day and month:
                    d, m = int(day), int(month)
                    if d > 31:
                        day, month = month, day
                    elif m > 12 and d <= 12:
                        day, month = month, day
                
                if year:
                    if len(year) == 2:
                        y = int(year)
                        year = ('19' if y > 50 else '20') + year
                    elif len(year) == 4 and year[0] not in '12':
                        year = '1' + year[1:]
            except ValueError:
                pass
            
            day = day.zfill(2) if day else '01'
            month = month.zfill(2) if month else '01'
            year = year if year and len(year) == 4 else '1900'
            
            return f"{day}.{month}.{year}"
        
        # Если не удалось разобрать — пробуем извлечь 8 цифр
        digits = ''.join(c for c in date_str if c.isdigit())
        if len(digits) == 8:
            return f"{digits[:2]}.{digits[2:4]}.{digits[4:]}"
        
        return date_str
    
    @staticmethod
    def validate_passport_number(number: str) -> str:
        """Валидация номера паспорта"""
        if not number:
            return number
        cleaned = AlphabetCorrector.fix_letters_in_numbers(number)
        digits = ''.join(c for c in cleaned if c.isdigit())
        if len(digits) >= 10:
            return f"{digits[:2]} {digits[2:4]} {digits[4:10]}"
        return number
    
    @staticmethod
    def validate_department_code(code: str) -> str:
        """Валидация кода подразделения XXX-XXX"""
        if not code:
            return code
        cleaned = AlphabetCorrector.fix_letters_in_numbers(code)
        digits = ''.join(c for c in cleaned if c.isdigit())
        if len(digits) == 6:
            return f"{digits[:3]}-{digits[3:]}"
        return code
    
    @staticmethod
    def validate_snils(number: str) -> str:
        """Валидация СНИЛС XXX-XXX-XXX XX"""
        if not number:
            return number
        cleaned = AlphabetCorrector.fix_letters_in_numbers(number)
        digits = ''.join(c for c in cleaned if c.isdigit())
        if len(digits) == 11:
            return f"{digits[:3]}-{digits[3:6]}-{digits[6:9]} {digits[9:]}"
        return number
    
    @staticmethod
    def validate_driver_license(number: str) -> str:
        """Валидация номера ВУ"""
        if not number:
            return number
        cleaned = AlphabetCorrector.fix_letters_in_numbers(number)
        digits = ''.join(c for c in cleaned if c.isdigit())
        if len(digits) == 10:
            return f"{digits[:2]} {digits[2:4]} {digits[4:]}"
        return number
    
    @staticmethod
    def validate_russian_name(name: str) -> str:
        """Валидация русского имени"""
        if not name:
            return name
        cleaned = AlphabetCorrector.to_cyrillic(name)
        cleaned = AlphabetCorrector.fix_digits_in_text(cleaned, 'rus')
        cleaned = cleaned.lstrip('.-')
        return cleaned.upper() if cleaned else cleaned
    
    @staticmethod
    def validate_english_name(name: str) -> str:
        """Валидация английского имени"""
        if not name:
            return name
        cleaned = AlphabetCorrector.to_latin(name)
        cleaned = cleaned.lstrip('.-')
        return cleaned.upper() if cleaned else cleaned
    
    @staticmethod
    def validate_sex(sex: str, lang: str = 'rus') -> str:
        """Валидация поля пола"""
        if not sex:
            return sex
        sex_upper = sex.upper().strip()
        if lang == 'rus':
            if 'М' in sex_upper or 'M' in sex_upper:
                return 'МУЖ.'
            elif 'Ж' in sex_upper or 'F' in sex_upper:
                return 'ЖЕН.'
        else:
            if 'M' in sex_upper or 'М' in sex_upper:
                return 'M'
            elif 'F' in sex_upper or 'Ж' in sex_upper:
                return 'F'
        return sex


class EnhancedPostprocessor:
    """Комплексная постобработка OCR результатов"""
    
    def process_field(self, text: str, field_name: str, doc_type: str = 'INTPASSPORT') -> str:
        """Обработка поля с учётом его типа"""
        if not text:
            return text
        
        field_lower = field_name.lower()
        
        if 'date' in field_lower:
            return FormatValidator.validate_date(text)
        
        if 'licence_number' in field_lower:
            if doc_type == 'SNILS':
                return FormatValidator.validate_snils(text)
            elif doc_type == 'DL':
                return FormatValidator.validate_driver_license(text)
            else:
                return FormatValidator.validate_passport_number(text)
        
        if 'organisation_code' in field_lower or 'department' in field_lower:
            return FormatValidator.validate_department_code(text)
        
        if 'sex' in field_lower:
            lang = 'rus' if '_ru' in field_lower else 'eng'
            return FormatValidator.validate_sex(text, lang)
        
        if '_ru' in field_lower and any(x in field_lower for x in ['name', 'last', 'first', 'middle']):
            return FormatValidator.validate_russian_name(text)
        
        if '_en' in field_lower and any(x in field_lower for x in ['name', 'last', 'first', 'middle']):
            return FormatValidator.validate_english_name(text)
        
        if '_ru' in field_lower:
            return AlphabetCorrector.to_cyrillic(text)
        
        if '_en' in field_lower:
            return AlphabetCorrector.to_latin(text)
        
        return text
    
    def process_all_fields(self, ocr_results: Dict[str, str], doc_type: str) -> Dict[str, str]:
        """Обработка всех полей"""
        return {name: self.process_field(text, name, doc_type) 
                for name, text in ocr_results.items()}


# ============================================================================
# ЧАСТЬ 3: ENSEMBLE OCR
# ============================================================================

class EnsembleOCR:
    """Ensemble OCR с голосованием между несколькими движками"""
    
    def __init__(self, lang: str = 'rus', use_easyocr: bool = True, 
                 use_paddleocr: bool = True):
        self.lang = lang
        self.use_easyocr = use_easyocr
        self.use_paddleocr = use_paddleocr
        self._easyocr_reader = None
        self._paddleocr = None
        self._internal_ocr = None
    
    def _init_easyocr(self):
        if self._easyocr_reader is None and self.use_easyocr:
            try:
                import easyocr
                langs = ['ru', 'en'] if self.lang == 'rus' else ['en']
                self._easyocr_reader = easyocr.Reader(langs, gpu=False, verbose=False)
            except Exception as e:
                print(f"[!] EasyOCR недоступен: {e}")
                self.use_easyocr = False
    
    def _init_paddleocr(self):
        if self._paddleocr is None and self.use_paddleocr:
            try:
                # Подавляем вывод PaddleOCR
                import logging
                logging.getLogger("ppocr").setLevel(logging.ERROR)
                logging.getLogger("paddle").setLevel(logging.ERROR)
                
                from paddleocr import PaddleOCR
                lang = 'ru' if self.lang == 'rus' else 'en'
                
                # Перенаправляем stdout чтобы скрыть "Creating model" сообщения
                import io
                import contextlib
                with contextlib.redirect_stdout(io.StringIO()):
                    self._paddleocr = PaddleOCR(
                        use_textline_orientation=False,
                        lang=lang
                    )
            except Exception as e:
                print(f"[!] PaddleOCR недоступен: {e}")
                self.use_paddleocr = False
    
    def set_internal_ocr(self, ocr_model):
        self._internal_ocr = ocr_model
    
    def _ocr_easyocr(self, image: np.ndarray) -> Tuple[str, float]:
        self._init_easyocr()
        if not self.use_easyocr or self._easyocr_reader is None:
            return "", 0.0
        try:
            img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else image
            results = self._easyocr_reader.readtext(img)
            if results:
                texts = [r[1] for r in results]
                confidences = [r[2] for r in results]
                return ' '.join(texts), np.mean(confidences) if confidences else 0.0
        except Exception:
            pass
        return "", 0.0
    
    def _ocr_paddleocr(self, image: np.ndarray) -> Tuple[str, float]:
        self._init_paddleocr()
        if not self.use_paddleocr or self._paddleocr is None:
            return "", 0.0
        try:
            img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            results = self._paddleocr.ocr(img, cls=False)
            if results and results[0]:
                texts, confidences = [], []
                for line in results[0]:
                    if line and len(line) >= 2:
                        texts.append(line[1][0])
                        confidences.append(line[1][1])
                return ' '.join(texts), np.mean(confidences) if confidences else 0.0
        except Exception:
            pass
        return "", 0.0
    
    def _ocr_internal(self, image: np.ndarray) -> Tuple[str, float]:
        if self._internal_ocr is None:
            return "", 0.0
        try:
            model_name = self._internal_ocr.model_name
            result = self._internal_ocr.predict(image)
            return result[model_name]['ocr_output'], 0.7
        except Exception:
            pass
        return "", 0.0

    def recognize(self, image: np.ndarray) -> Dict:
        """Распознавание с ensemble"""
        results = []
        
        text, conf = self._ocr_internal(image)
        if text:
            results.append(('internal', text, conf))
        
        if self.use_easyocr:
            text, conf = self._ocr_easyocr(image)
            if text:
                results.append(('easyocr', text, conf))
        
        if self.use_paddleocr:
            text, conf = self._ocr_paddleocr(image)
            if text:
                results.append(('paddleocr', text, conf))
        
        if not results:
            return {'text': '', 'confidence': 0.0, 'method': 'none'}
        
        best_text, best_conf, best_method = self._vote(results)
        return {'text': best_text, 'confidence': best_conf, 'method': best_method}
    
    def _vote(self, results: List[Tuple[str, str, float]]) -> Tuple[str, float, str]:
        """Голосование между результатами"""
        if len(results) == 1:
            return results[0][1], results[0][2], results[0][0]
        
        normalized = [(m, t.upper().strip(), c) for m, t, c in results]
        texts = [t for _, t, _ in normalized]
        
        if len(set(texts)) == 1:
            best_idx = np.argmax([c for _, _, c in normalized])
            return results[best_idx][1], 0.95, results[best_idx][0]
        
        similarity_scores = []
        for i, (m1, t1, c1) in enumerate(normalized):
            score = c1
            for j, (m2, t2, c2) in enumerate(normalized):
                if i != j:
                    sim = difflib.SequenceMatcher(None, t1, t2).ratio()
                    score += sim * c2
            similarity_scores.append((i, score))
        
        best_idx = max(similarity_scores, key=lambda x: x[1])[0]
        return results[best_idx][1], results[best_idx][2], results[best_idx][0]


# ============================================================================
# ЧАСТЬ 4: УЛУЧШЕННАЯ ДЕТЕКЦИЯ
# ============================================================================

class ImprovedFieldDetection:
    """Улучшенная детекция и фильтрация текстовых полей"""
    
    def __init__(self, min_area: int = 50, min_confidence: float = 0.25,
                 iou_threshold: float = 0.4):
        self.min_area = min_area
        self.min_confidence = min_confidence
        self.iou_threshold = iou_threshold
    
    def filter_detections(self, bboxes: List, patches: List) -> Tuple[List, List]:
        """Фильтрация детекций"""
        if not bboxes:
            return [], []
        
        filtered_bboxes, filtered_patches = [], []
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox[:4]
            conf = bbox[4] if len(bbox) > 4 else 1.0
            field_name = bbox[-1] if len(bbox) > 5 else ''
            
            if conf < self.min_confidence:
                continue
            
            w, h = x2 - x1, y2 - y1
            if w * h < self.min_area:
                continue
            
            # Licence_number может быть вертикальным, не фильтруем по aspect ratio
            # для важных полей
            important_fields = ['Licence_number', 'Issue_organisation_code', 
                               'Birth_date', 'Issue_date', 'Expiration_date']
            if field_name not in important_fields:
                aspect = w / max(h, 1)
                if aspect < 0.1 or aspect > 30:
                    continue
            
            filtered_bboxes.append(bbox)
            if i < len(patches):
                filtered_patches.append(patches[i])
        
        return filtered_bboxes, filtered_patches
    
    def remove_duplicates(self, bboxes: List, patches: List, 
                          class_names: List[str] = None) -> Tuple[List, List]:
        """Удаление дубликатов по классам"""
        if class_names is None:
            class_names = ['Licence_number', 'Issue_organisation_code']
        
        for class_name in class_names:
            indices = [(i, bbox[4] if len(bbox) > 4 else 0) 
                      for i, bbox in enumerate(bboxes) if bbox[-1] == class_name]
            
            if len(indices) > 1:
                indices.sort(key=lambda x: -x[1])
                to_remove = set(idx for idx, _ in indices[1:])
                bboxes = [b for i, b in enumerate(bboxes) if i not in to_remove]
                patches = [p for i, p in enumerate(patches) if i not in to_remove]
        
        return bboxes, patches


# ============================================================================
# ЧАСТЬ 5: АУГМЕНТАЦИЯ ДЛЯ ОБУЧЕНИЯ
# ============================================================================

class OCRAugmentation:
    """Аугментация изображений для обучения OCR"""
    
    def __init__(self, brightness_range=(0.7, 1.3), contrast_range=(0.7, 1.3),
                 noise_prob=0.3, blur_prob=0.2, perspective_prob=0.3):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.noise_prob = noise_prob
        self.blur_prob = blur_prob
        self.perspective_prob = perspective_prob
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        aug = image.copy()
        
        if random.random() < 0.5:
            brightness = random.uniform(*self.brightness_range)
            contrast = random.uniform(*self.contrast_range)
            aug = aug.astype(np.float32) * contrast + (brightness - 1) * 127
            aug = np.clip(aug, 0, 255).astype(np.uint8)
        
        if random.random() < self.noise_prob:
            noise = np.random.normal(0, random.uniform(5, 25), aug.shape)
            aug = np.clip(aug.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        if random.random() < self.blur_prob:
            ksize = random.choice([3, 5])
            aug = cv2.GaussianBlur(aug, (ksize, ksize), 0)
        
        if random.random() < self.perspective_prob:
            h, w = aug.shape[:2]
            max_shift = min(h, w) * 0.05
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst = np.float32([
                [random.uniform(0, max_shift), random.uniform(0, max_shift)],
                [w - random.uniform(0, max_shift), random.uniform(0, max_shift)],
                [w - random.uniform(0, max_shift), h - random.uniform(0, max_shift)],
                [random.uniform(0, max_shift), h - random.uniform(0, max_shift)]
            ])
            M = cv2.getPerspectiveTransform(src, dst)
            aug = cv2.warpPerspective(aug, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        return aug


# ============================================================================
# ЧАСТЬ 6: ОЦЕНКА КАЧЕСТВА ИЗОБРАЖЕНИЯ
# ============================================================================

class ImageQualityAssessor:
    """
    Оценка качества изображения и уверенности распознавания.
    Возвращает score от 0 до 100%.
    """
    
    def __init__(self, min_confidence: float = 70.0):
        """
        Args:
            min_confidence: минимальная уверенность для принятия изображения (0-100)
        """
        self.min_confidence = min_confidence
    
    def assess_image_quality(self, image: np.ndarray) -> Dict[str, float]:
        """
        Оценивает качество изображения по нескольким метрикам.
        
        Returns:
            dict с метриками качества
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # 1. Резкость (Laplacian variance)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = laplacian.var()
        sharpness_score = min(100, sharpness / 5)  # Нормализация
        
        # 2. Контраст
        contrast = gray.std()
        contrast_score = min(100, contrast / 0.6)
        
        # 3. Яркость
        brightness = gray.mean()
        # Оптимальная яркость ~128, штраф за слишком тёмное/светлое
        brightness_score = 100 - abs(brightness - 128) / 1.28
        
        # 4. Размер изображения
        h, w = gray.shape[:2]
        size_score = min(100, (h * w) / 10000)  # Минимум ~100x100
        
        # 5. Шум (оценка через разницу с размытой версией)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = np.abs(gray.astype(float) - blurred.astype(float)).mean()
        noise_score = max(0, 100 - noise * 5)
        
        return {
            'sharpness': round(sharpness_score, 1),
            'contrast': round(contrast_score, 1),
            'brightness': round(brightness_score, 1),
            'size': round(size_score, 1),
            'noise': round(noise_score, 1),
        }
    
    def assess_detection_confidence(self, bboxes: List, doc_type: str) -> Dict[str, float]:
        """
        Оценивает уверенность детекции полей.
        """
        if not bboxes:
            return {'detection': 0.0, 'field_count': 0}
        
        # Средняя уверенность детекций
        confidences = [bbox[4] for bbox in bboxes if len(bbox) > 4]
        avg_conf = np.mean(confidences) * 100 if confidences else 0
        
        # Количество найденных полей
        config = DOC_CONFIGS.get(doc_type, DOC_CONFIGS['INTPASSPORT'])
        expected_fields = len(config.en_fields) + len(config.ru_fields)
        found_fields = len(bboxes)
        field_ratio = min(100, (found_fields / max(expected_fields, 1)) * 100)
        
        return {
            'detection': round(avg_conf, 1),
            'field_count': found_fields,
            'field_ratio': round(field_ratio, 1),
        }
    
    def calculate_overall_confidence(self, 
                                     image_quality: Dict[str, float],
                                     detection_quality: Dict[str, float],
                                     angle_confidence: float) -> float:
        """
        Вычисляет общую уверенность распознавания.
        
        Returns:
            float: уверенность от 0 до 100
        """
        # Веса для разных метрик
        weights = {
            'sharpness': 0.15,
            'contrast': 0.10,
            'brightness': 0.05,
            'noise': 0.10,
            'detection': 0.30,
            'field_ratio': 0.20,
            'angle': 0.10,
        }
        
        score = 0
        score += image_quality.get('sharpness', 0) * weights['sharpness']
        score += image_quality.get('contrast', 0) * weights['contrast']
        score += image_quality.get('brightness', 0) * weights['brightness']
        score += image_quality.get('noise', 0) * weights['noise']
        score += detection_quality.get('detection', 0) * weights['detection']
        score += detection_quality.get('field_ratio', 0) * weights['field_ratio']
        score += (angle_confidence * 100) * weights['angle']
        
        return round(score, 1)
    
    def is_acceptable(self, confidence: float) -> bool:
        """Проверяет, достаточна ли уверенность"""
        return confidence >= self.min_confidence
    
    def get_recommendation(self, confidence: float, image_quality: Dict) -> str:
        """Возвращает рекомендацию по улучшению качества"""
        if confidence >= self.min_confidence:
            return "Качество изображения достаточное для распознавания."
        
        issues = []
        
        if image_quality.get('sharpness', 100) < 50:
            issues.append("изображение размытое — сделайте более чёткое фото")
        if image_quality.get('contrast', 100) < 50:
            issues.append("низкий контраст — улучшите освещение")
        if image_quality.get('brightness', 100) < 50:
            issues.append("неправильная яркость — избегайте слишком тёмных/светлых фото")
        if image_quality.get('noise', 100) < 50:
            issues.append("много шума — используйте лучшую камеру")
        
        if not issues:
            issues.append("недостаточно полей документа видно на фото")
        
        return f"Качество недостаточное ({confidence:.0f}%). Рекомендации: " + "; ".join(issues)


# ============================================================================
# ЧАСТЬ 7: КОНФИГУРАЦИЯ ДОКУМЕНТОВ
# ============================================================================

@dataclass
class DocumentConfig:
    """Конфигурация типа документа"""
    en_fields: List[str] = field(default_factory=list)
    ru_fields: List[str] = field(default_factory=list)
    needed_split: List[str] = field(default_factory=list)
    needs_licence_rotation: bool = False


DOC_CONFIGS = {
    'INTPASSPORT': DocumentConfig(
        en_fields=["Licence_number", "Issue_date", "Expiration_date", 
                   "Birth_date", "Issue_organisation_code"],
        ru_fields=["Last_name_ru", "First_name_ru", "Birth_place_ru", 
                   "Issue_organization_ru", "Living_region_ru", 
                   "Middle_name_ru", "Sex_ru"],
        needed_split=["Licence_number", "Birth_place_ru", "Issue_organization_ru"],
        needs_licence_rotation=True,
    ),
    'EXTPASSPORT': DocumentConfig(
        en_fields=["Last_name_en", "First_name_en", "Licence_number", "Issue_date",
                   "Expiration_date", "Birth_date", "Birth_place_en",
                   "Issue_organization_en", "Living_region_en", "Sex_en",
                   "Issue_organisation_code", "Middle_name_en"],
        ru_fields=["Last_name_ru", "First_name_ru", "Birth_place_ru", 
                   "Issue_organization_ru", "Living_region_ru", "Middle_name_ru", "Sex_ru"],
        needed_split=["Licence_number", "Birth_place_ru", "Birth_place_en"],
        needs_licence_rotation=False,
    ),
    'DL': DocumentConfig(
        en_fields=["Last_name_en", "First_name_en", "Licence_number", "Issue_date",
                   "Expiration_date", "Driver_class", "Birth_date", "Birth_place_en",
                   "Issue_organization_en", "Living_region_en", 
                   "Issue_organisation_code", "Middle_name_en"],
        ru_fields=["Last_name_ru", "First_name_ru", "Birth_place_ru", 
                   "Issue_organization_ru", "Living_region_ru", "Middle_name_ru"],
        needed_split=["Licence_number", "Driver_class", "Birth_place_ru", 
                      "Birth_place_en", "Living_region_ru", "Living_region_en"],
        needs_licence_rotation=False,
    ),
    'SNILS': DocumentConfig(
        en_fields=["Licence_number", "Issue_date", "Birth_date"],
        ru_fields=["Last_name_ru", "First_name_ru", "Birth_place_ru", 
                   "Middle_name_ru", "Sex_ru"],
        needed_split=["Last_name_ru", "First_name_ru", "Licence_number", 
                      "Issue_date", "Birth_date", "Birth_place_ru", 
                      "Middle_name_ru", "Sex_ru"],
        needs_licence_rotation=False,
    ),
    'INN': DocumentConfig(
        en_fields=[],
        ru_fields=["Last_name_ru", "First_name_ru", "Middle_name_ru", 
                   "Birth_date", "Birth_place_ru", "Sex_ru"],
        needed_split=[],
        needs_licence_rotation=False,
    ),
}


# ============================================================================
# ЧАСТЬ 7: ГЛАВНЫЙ КЛАСС SMART OCR
# ============================================================================

class SmartOCR:
    """
    Интеллектуальная система распознавания российских документов.
    
    Объединяет все улучшения в единый pipeline:
    - Автоматическое определение типа документа
    - Улучшенная предобработка изображений
    - Ensemble OCR (опционально)
    - Постобработка с валидацией форматов
    - Исправление смешения алфавитов
    """
    
    def __init__(self,
                 model_format: str = 'ONNX',
                 device: str = 'cpu',
                 verbose: bool = False,
                 use_preprocessing: bool = True,
                 use_postprocessing: bool = True,
                 use_ensemble: bool = False):
        
        self.model_format = model_format
        self.device = device
        self.verbose = verbose
        self.use_preprocessing = use_preprocessing
        self.use_postprocessing = use_postprocessing
        self.use_ensemble = use_ensemble
        
        # Pipeline модули
        self._angle90 = None
        self._doc_detector = None
        self._text_fields = None
        self._words_detector = None
        self._ocr_ru = None
        self._ocr_en = None
        
        # Улучшения
        self._preprocessor = EnhancedPreprocessing() if use_preprocessing else None
        self._postprocessor = EnhancedPostprocessor() if use_postprocessing else None
        self._field_detector = ImprovedFieldDetection()
        self._quality_assessor = ImageQualityAssessor(min_confidence=70.0)
        self._ensemble_ru = None
        self._ensemble_en = None
        
        self._loaded = False
    
    def set_min_confidence(self, min_confidence: float):
        """
        Устанавливает минимальный порог уверенности для принятия изображения.
        
        Args:
            min_confidence: значение от 0 до 100 (по умолчанию 70)
        """
        self._quality_assessor.min_confidence = min_confidence
    
    def get_min_confidence(self) -> float:
        """Возвращает текущий порог уверенности"""
        return self._quality_assessor.min_confidence
    
    def _load_models(self):
        """Загрузка моделей"""
        if self._loaded:
            return
        
        from russian_docs_ocr.document_processing.pipeline_modules import (
            Angle90, DocDetector, TextFieldsDetector, WordsDetector, OCRRus, OCREngNums
        )
        
        if self.verbose:
            print("Загрузка моделей...")
        
        self._angle90 = Angle90(model_format=self.model_format, device=self.device, 
                                verbose=self.verbose)
        self._doc_detector = DocDetector(model_format=self.model_format, device=self.device,
                                         verbose=self.verbose)
        self._text_fields = TextFieldsDetector(model_format=self.model_format, device=self.device,
                                               verbose=self.verbose)
        self._words_detector = WordsDetector(model_format=self.model_format, device=self.device,
                                             verbose=self.verbose)
        
        ocr_format = 'ONNX' if self.model_format == 'OpenVINO' else self.model_format
        self._ocr_ru = OCRRus(model_format=ocr_format, device=self.device, verbose=self.verbose)
        self._ocr_en = OCREngNums(model_format=ocr_format, device=self.device, verbose=self.verbose)
        
        if self.use_ensemble:
            self._ensemble_ru = EnsembleOCR(lang='rus')
            self._ensemble_ru.set_internal_ocr(self._ocr_ru)
            self._ensemble_en = EnsembleOCR(lang='eng')
            self._ensemble_en.set_internal_ocr(self._ocr_en)
        
        self._loaded = True
    
    def _load_image(self, img_path: str, max_size: int = 1500) -> np.ndarray:
        """Загрузка и ресайз изображения"""
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Не удалось загрузить: {img_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        h, w = img.shape[:2]
        ratio = max(max(h, w) / max_size, 1)
        if ratio > 1:
            img = cv2.resize(img, (int(w / ratio), int(h / ratio)), 
                            interpolation=cv2.INTER_LINEAR)
        return img
    
    def _fix_perspective(self, img: np.ndarray) -> np.ndarray:
        """Исправление перспективы"""
        result = self._doc_detector.predict_transform(img)
        if result and 'DocDetector' in result:
            warped = result['DocDetector'].get('warped_img')
            if warped is not None:
                return warped
        return img
    
    def _detect_fields(self, img: np.ndarray) -> Dict:
        """Детекция текстовых полей"""
        result = self._text_fields.predict_transform(img)
        if result and 'TextFieldsDetector' in result:
            return result['TextFieldsDetector']
        return {'bbox': [], 'warped_img': []}
    
    def _split_words(self, patch: np.ndarray) -> List[np.ndarray]:
        """Разбиение на слова"""
        result = self._words_detector.predict_transform(patch)
        if result and 'WordsDetector' in result:
            return result['WordsDetector']['warped_img']
        return [patch]

    def _detect_doc_type(self, bboxes: List, image: np.ndarray = None) -> str:
        """
        Определение типа документа по найденным полям и содержимому
        
        Args:
            bboxes: список найденных полей
            image: изображение документа (опционально, для дополнительной проверки)
        """
        field_names = [bbox[-1] for bbox in bboxes]
        field_set = set(field_names)
        
        # Проверка на ИНН через быстрое OCR
        if image is not None:
            is_inn = self._check_if_inn(image)
            if is_inn:
                return 'INN'
        
        scores = {}
        for doc_type, config in DOC_CONFIGS.items():
            all_fields = config.en_fields + config.ru_fields
            scores[doc_type] = sum(1 for f in field_names if f in all_fields)
        
        # Эвристика для СНИЛС
        snils_core = {'Licence_number', 'Last_name_ru', 'First_name_ru', 'Birth_date'}
        passport_only = {'Issue_organization_ru', 'Living_region_ru', 'Issue_organisation_code'}
        
        if snils_core.issubset(field_set) and not any(f in field_set for f in passport_only):
            if len(field_names) <= 10:
                return 'SNILS'
            scores['SNILS'] += 2
        
        if 'Driver_class' in field_names:
            return 'DL'
        
        if scores:
            best_type, best_score = max(scores.items(), key=lambda x: x[1])
            if best_score > 0:
                return best_type
        
        return 'INTPASSPORT'
    
    def _check_if_inn(self, image: np.ndarray) -> bool:
        """
        Быстрая проверка - является ли документ ИНН
        Ищет ключевые слова: "ИНН", "СВИДЕТЕЛЬСТВО", "НАЛОГОПЛАТЕЛЬЩИКА"
        
        Args:
            image: изображение документа
            
        Returns:
            True если это ИНН
        """
        try:
            # Используем быстрый OCR для поиска ключевых слов
            if self._ocr_ru is None:
                return False
            
            # Берём верхнюю часть документа (обычно там заголовок)
            h, w = image.shape[:2]
            top_part = image[:h//3, :]
            
            # Быстрое распознавание
            result = self._ocr_ru.predict(top_part)
            if 'OCRRus' in result:
                text = result['OCRRus']['ocr_output'].upper()
                
                # Ключевые слова ИНН
                inn_keywords = ['ИНН', 'СВИДЕТЕЛЬСТВО', 'НАЛОГОПЛАТЕЛЬЩИК', 'ПРИСВОЕНИЕМ']
                
                # Если найдено хотя бы 2 ключевых слова - это ИНН
                found_keywords = sum(1 for keyword in inn_keywords if keyword in text)
                if found_keywords >= 2:
                    if self.verbose:
                        print(f"[Детектор] Обнаружен ИНН (найдено {found_keywords} ключевых слов)")
                    return True
            
            return False
            
        except Exception as e:
            if self.verbose:
                print(f"[Детектор] Ошибка проверки ИНН: {e}")
            return False
    
    def _find_best_orientation(self, img: np.ndarray, doc_type: str) -> Tuple[np.ndarray, int]:
        """Поиск лучшей ориентации"""
        rotations = [
            (0, img),
            (90, cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
            (180, cv2.rotate(img, cv2.ROTATE_180)),
            (270, cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ]
        
        best_img, best_angle, best_count = img, 0, 0
        config = DOC_CONFIGS.get(doc_type, DOC_CONFIGS['INTPASSPORT'])
        all_fields = config.en_fields + config.ru_fields
        
        for angle, rotated in rotations:
            doc_img = self._fix_perspective(rotated)
            fields = self._detect_fields(doc_img)
            count = sum(1 for b in fields.get('bbox', []) if b[-1] in all_fields)
            
            if self.verbose:
                print(f"    {angle:3d}°: {count} полей")
            
            if count > best_count:
                best_count, best_img, best_angle = count, rotated, angle
        
        return best_img, best_angle
    
    def _ocr_field(self, patches: List[np.ndarray], field_name: str, 
                   doc_type: str) -> str:
        """OCR для одного поля"""
        config = DOC_CONFIGS.get(doc_type, DOC_CONFIGS['INTPASSPORT'])
        is_ru = field_name in config.ru_fields
        
        words = []
        for patch in patches:
            # Предобработка
            if self._preprocessor:
                processed = self._preprocessor.process(patch)
            else:
                processed = patch
            
            # OCR
            if self.use_ensemble:
                ensemble = self._ensemble_ru if is_ru else self._ensemble_en
                result = ensemble.recognize(patch)
                text = result['text']
            else:
                if is_ru:
                    result = self._ocr_ru.predict(patch)
                    text = result['OCRRus']['ocr_output']
                    text = self._ocr_ru.fix_errors(field_type=field_name, text=text)
                else:
                    result = self._ocr_en.predict(patch)
                    text = result['OCREngNums']['ocr_output']
                    text = self._ocr_en.fix_errors(field_type=field_name, text=text)
            
            words.append(text)
        
        # Объединение
        if 'date' in field_name.lower() and doc_type != 'SNILS':
            result_text = '.'.join(words)
        else:
            result_text = ' '.join(words)
        
        # Постобработка
        if self._postprocessor:
            result_text = self._postprocessor.process_field(result_text, field_name, doc_type)
        
        return result_text

    def process(self, image_path: str, debug_save: bool = False, 
                skip_quality_check: bool = False) -> Dict:
        """
        Главный метод обработки документа.
        
        Args:
            image_path: путь к изображению
            debug_save: сохранять отладочные изображения
            skip_quality_check: пропустить проверку качества (для принудительной обработки)
        
        Returns:
            dict с результатами распознавания
            Если качество недостаточное, возвращает:
            {
                'accepted': False,
                'confidence': float,
                'recommendation': str,
                'quality_details': dict
            }
        """
        start_time = time.time()
        
        # Загрузка моделей
        self._load_models()
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"SMART OCR - Обработка: {image_path}")
            print(f"{'='*60}")
            print(f"Режим: preprocessing={self.use_preprocessing}, "
                  f"postprocessing={self.use_postprocessing}, "
                  f"ensemble={self.use_ensemble}")
        
        # Загрузка изображения
        img = self._load_image(image_path)
        
        # Оценка качества изображения
        image_quality = self._quality_assessor.assess_image_quality(img)
        
        # Первичная детекция для определения типа
        img_perspective = self._fix_perspective(img)
        fields = self._detect_fields(img_perspective)
        bboxes = fields.get('bbox', [])
        
        # Определение типа документа (передаём изображение для проверки на ИНН)
        doc_type = self._detect_doc_type(bboxes, img_perspective)
        if self.verbose:
            print(f"\nТип документа: {doc_type}")
        
        # Если обнаружен ИНН, используем специализированный метод
        if doc_type == 'INN':
            if self.verbose:
                print("Переключение на специализированный распознаватель ИНН...")
            return self.process_inn(image_path)
        
        # Оценка качества детекции
        detection_quality = self._quality_assessor.assess_detection_confidence(bboxes, doc_type)
        
        # Определение ориентации
        result = self._angle90.predict(img)
        angle = result['Angle90']['angle']
        conf = result['Angle90']['confidence']
        angle_confidence = conf
        
        if self.verbose:
            print(f"Angle90: {angle}°, confidence={conf:.2f}")
        
        if conf > 0.7 and angle != 0:
            for _ in range(angle // 90):
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if self.verbose:
                print(f"Применён поворот на {angle}°")
        elif conf <= 0.7:
            if self.verbose:
                print("Поиск лучшей ориентации...")
            img, best_angle = self._find_best_orientation(img, doc_type)
            if self.verbose:
                print(f"Выбрана ориентация: {best_angle}°")
        
        if debug_save:
            cv2.imwrite(str(Path(image_path).with_suffix('.debug_angle.jpg')),
                       cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Исправление перспективы
        img = self._fix_perspective(img)
        
        if debug_save:
            cv2.imwrite(str(Path(image_path).with_suffix('.debug_perspective.jpg')),
                       cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Детекция полей
        fields = self._detect_fields(img)
        bboxes = fields.get('bbox', [])
        patches = fields.get('warped_img', [])
        
        if self.verbose:
            print(f"\nНайдено полей (до фильтрации): {len(bboxes)}")
            detected_names = [b[-1] for b in bboxes if len(b) > 5]
            print(f"  Поля: {', '.join(detected_names)}")
        
        # Фильтрация и удаление дубликатов
        bboxes, patches = self._field_detector.filter_detections(bboxes, patches)
        bboxes, patches = self._field_detector.remove_duplicates(bboxes, patches)
        
        if self.verbose:
            print(f"После фильтрации: {len(bboxes)} полей")
        
        # Обновляем оценку качества детекции после фильтрации
        detection_quality = self._quality_assessor.assess_detection_confidence(bboxes, doc_type)
        
        # Вычисляем общую уверенность
        overall_confidence = self._quality_assessor.calculate_overall_confidence(
            image_quality, detection_quality, angle_confidence
        )
        
        if self.verbose:
            print(f"\n--- ОЦЕНКА КАЧЕСТВА ---")
            print(f"  Качество изображения: резкость={image_quality['sharpness']:.0f}%, "
                  f"контраст={image_quality['contrast']:.0f}%, шум={image_quality['noise']:.0f}%")
            print(f"  Качество детекции: уверенность={detection_quality['detection']:.0f}%, "
                  f"полей={detection_quality['field_count']}")
            print(f"  ОБЩАЯ УВЕРЕННОСТЬ: {overall_confidence:.1f}%")
        
        # Проверка порога уверенности
        if not skip_quality_check and not self._quality_assessor.is_acceptable(overall_confidence):
            recommendation = self._quality_assessor.get_recommendation(overall_confidence, image_quality)
            
            if self.verbose:
                print(f"\n⚠️  КАЧЕСТВО НЕДОСТАТОЧНОЕ!")
                print(f"  {recommendation}")
            
            elapsed = time.time() - start_time
            return {
                'accepted': False,
                'confidence': overall_confidence,
                'min_confidence': self._quality_assessor.min_confidence,
                'recommendation': recommendation,
                'quality_details': {
                    'image': image_quality,
                    'detection': detection_quality,
                    'angle_confidence': round(angle_confidence * 100, 1),
                },
                'document_type': doc_type,
                'detected_fields': len(bboxes),
                'processing_time': round(elapsed, 2),
            }
        
        # Конфигурация документа
        config = DOC_CONFIGS.get(doc_type, DOC_CONFIGS['INTPASSPORT'])
        all_fields = config.en_fields + config.ru_fields
        
        # Поворот Licence_number если нужно
        if config.needs_licence_rotation:
            for i, bbox in enumerate(bboxes):
                if bbox[-1] == 'Licence_number' and i < len(patches):
                    patches[i] = cv2.rotate(patches[i], cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        # OCR каждого поля
        if self.verbose:
            print("\nOCR полей:")
        
        ocr_results = {}
        for i, bbox in enumerate(bboxes):
            field_name = bbox[-1]
            if field_name not in all_fields:
                continue
            
            patch = patches[i] if i < len(patches) else None
            if patch is None:
                continue
            
            # Разбиение на слова
            if field_name in config.needed_split:
                word_patches = self._split_words(patch)
            else:
                word_patches = [patch]
            
            # OCR
            text = self._ocr_field(word_patches, field_name, doc_type)
            text = text.replace('  ', ' ').strip()
            
            if text:
                if field_name in ocr_results:
                    ocr_results[field_name] += ' ' + text
                else:
                    ocr_results[field_name] = text
                
                if self.verbose:
                    print(f"  {field_name}: '{text}'")
        
        # Конвертация полей
        converted_fields = self._convert_fields(ocr_results, doc_type)
        
        elapsed = time.time() - start_time
        
        if self.verbose:
            print(f"\nВремя обработки: {elapsed:.2f}с")
            print(f"Распознано полей: {len(ocr_results)}")
            print(f"✓ Изображение принято (уверенность: {overall_confidence:.1f}%)")
        
        return {
            'accepted': True,
            'confidence': overall_confidence,
            'document_type': doc_type,
            'fields': converted_fields,
            'raw_ocr': ocr_results,
            'detected_fields': len(bboxes),
            'processing_time': round(elapsed, 2),
            'quality_details': {
                'image': image_quality,
                'detection': detection_quality,
                'angle_confidence': round(angle_confidence * 100, 1),
            }
        }

    def process_inn(self, image_path: str) -> Dict:
        """
        Специальный метод для обработки документов ИНН.
        Использует INNRecognizer для более точного распознавания.
        
        Args:
            image_path: путь к изображению ИНН
            
        Returns:
            dict с результатами распознавания ИНН
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"SMART OCR - Обработка ИНН: {image_path}")
            print(f"{'='*60}")
        
        try:
            # Используем специализированный распознаватель ИНН
            from russian_docs_ocr.document_processing.pipeline_modules.inn_recognizer import INNRecognizer
            
            inn_recognizer = INNRecognizer(
                use_paddle=True,
                use_easy=True,
                verbose=self.verbose
            )
            
            # Распознаём ИНН
            inn_result = inn_recognizer.recognize(image_path)
            
            # Формируем результат в формате SmartOCR
            fields = {}
            
            if inn_result['ИНН']:
                fields['inn_number'] = inn_result['ИНН']
            
            fio = inn_result.get('ФИО', {})
            if fio.get('фамилия'):
                fields['surname'] = fio['фамилия']
            if fio.get('имя'):
                fields['name'] = fio['имя']
            if fio.get('отчество'):
                fields['patronymic'] = fio['отчество']
            
            if inn_result.get('дата_рождения'):
                fields['birth_date'] = inn_result['дата_рождения']
            
            if inn_result.get('место_рождения'):
                fields['birth_place'] = inn_result['место_рождения']
            
            if inn_result.get('пол'):
                fields['sex'] = inn_result['пол']
            
            confidence = inn_result.get('confidence', 0.0) * 100
            
            elapsed = time.time() - start_time
            
            if self.verbose:
                print(f"\nВремя обработки: {elapsed:.2f}с")
                print(f"Распознано полей: {len(fields)}")
                print(f"Уверенность: {confidence:.1f}%")
            
            return {
                'accepted': True,
                'confidence': round(confidence, 1),
                'document_type': 'INN',
                'fields': fields,
                'raw_ocr': inn_result,
                'detected_fields': len(fields),
                'processing_time': round(elapsed, 2),
            }
            
        except Exception as e:
            if self.verbose:
                print(f"[!] Ошибка обработки ИНН: {e}")
            
            elapsed = time.time() - start_time
            return {
                'accepted': False,
                'confidence': 0.0,
                'document_type': 'INN',
                'fields': {},
                'error': str(e),
                'processing_time': round(elapsed, 2),
            }

    def _convert_fields(self, ocr_results: Dict, doc_type: str) -> Dict:
        """Конвертация полей в удобный формат"""
        if doc_type == 'INTPASSPORT':
            return self._convert_intpassport(ocr_results)
        elif doc_type == 'EXTPASSPORT':
            return self._convert_extpassport(ocr_results)
        elif doc_type == 'DL':
            return self._convert_dl(ocr_results)
        elif doc_type == 'SNILS':
            return self._convert_snils(ocr_results)
        elif doc_type == 'INN':
            return self._convert_inn(ocr_results)
        return ocr_results
    
    def _convert_intpassport(self, ocr: Dict) -> Dict:
        fields = {}
        mapping = {
            'Last_name_ru': 'surname', 'First_name_ru': 'name',
            'Middle_name_ru': 'patronymic', 'Birth_date': 'birth_date',
            'Birth_place_ru': 'birth_place', 'Sex_ru': 'sex',
            'Issue_date': 'issue_date', 'Issue_organisation_code': 'department_code',
            'Issue_organization_ru': 'issued_by', 'Licence_number': 'passport_number',
        }
        for src, dst in mapping.items():
            if src in ocr and ocr[src]:
                fields[dst] = ocr[src]
        
        if 'passport_number' in fields:
            pn = fields['passport_number'].replace(' ', '')
            if len(pn) >= 10:
                fields['series'] = f"{pn[:2]} {pn[2:4]}"
                fields['number'] = pn[4:10]
                del fields['passport_number']
        
        if 'sex' in fields:
            sex = fields['sex'].upper()
            fields['sex'] = 'МУЖ.' if 'М' in sex else 'ЖЕН.' if 'Ж' in sex else fields['sex']
        
        return fields
    
    def _convert_extpassport(self, ocr: Dict) -> Dict:
        fields = {}
        for key in ['Last_name_ru', 'First_name_ru', 'Middle_name_ru', 'Birth_place_ru']:
            if key in ocr:
                fields[key.replace('_ru', '').lower() + '_ru'] = ocr[key]
        for key in ['Last_name_en', 'First_name_en', 'Middle_name_en', 'Birth_place_en']:
            if key in ocr:
                fields[key.replace('_en', '').lower() + '_en'] = ocr[key]
        for key, dst in [('Licence_number', 'passport_number'), ('Birth_date', 'birth_date'),
                         ('Issue_date', 'issue_date'), ('Expiration_date', 'expiration_date'),
                         ('Issue_organisation_code', 'department_code')]:
            if key in ocr:
                fields[dst] = ocr[key]
        return fields
    
    def _convert_dl(self, ocr: Dict) -> Dict:
        fields = {}
        for key in ['Last_name_ru', 'First_name_ru', 'Middle_name_ru', 
                    'Birth_place_ru', 'Living_region_ru']:
            if key in ocr:
                fields[key.lower()] = ocr[key]
        for key in ['Last_name_en', 'First_name_en', 'Middle_name_en', 
                    'Birth_place_en', 'Living_region_en']:
            if key in ocr:
                fields[key.lower()] = ocr[key]
        for key, dst in [('Licence_number', 'license_number'), ('Driver_class', 'driver_class'),
                         ('Birth_date', 'birth_date'), ('Issue_date', 'issue_date'),
                         ('Expiration_date', 'expiration_date'), 
                         ('Issue_organisation_code', 'department_code')]:
            if key in ocr:
                fields[dst] = ocr[key]
        return fields
    
    def _convert_snils(self, ocr: Dict) -> Dict:
        fields = {}
        for key, dst in [('Last_name_ru', 'surname'), ('First_name_ru', 'name'),
                         ('Middle_name_ru', 'patronymic'), ('Birth_date', 'birth_date'),
                         ('Birth_place_ru', 'birth_place'), ('Licence_number', 'snils_number'),
                         ('Issue_date', 'issue_date')]:
            if key in ocr:
                fields[dst] = ocr[key]
        if 'Sex_ru' in ocr:
            sex = ocr['Sex_ru'].upper()
            fields['sex'] = 'МУЖ.' if 'М' in sex else 'ЖЕН.' if 'Ж' in sex else sex
        return fields
    
    def _convert_inn(self, ocr: Dict) -> Dict:
        """Конвертация полей ИНН"""
        fields = {}
        for key, dst in [('Last_name_ru', 'surname'), ('First_name_ru', 'name'),
                         ('Middle_name_ru', 'patronymic'), ('Birth_date', 'birth_date'),
                         ('Birth_place_ru', 'birth_place')]:
            if key in ocr:
                fields[dst] = ocr[key]
        if 'Sex_ru' in ocr:
            sex = ocr['Sex_ru'].upper()
            fields['sex'] = 'МУЖ.' if 'М' in sex else 'ЖЕН.' if 'Ж' in sex else sex
        # ИНН обрабатывается отдельно через INNRecognizer
        if 'inn_number' in ocr:
            fields['inn_number'] = ocr['inn_number']
        return fields
    
    def process_and_save(self, image_path: str, output_path: str = None, 
                         debug: bool = False, skip_quality_check: bool = False) -> Dict:
        """Обработка и сохранение результата"""
        result = self.process(image_path, debug_save=debug, skip_quality_check=skip_quality_check)
        
        if output_path is None:
            output_path = str(Path(image_path).with_suffix('.smart_result.json'))
        
        # Конвертируем numpy типы для JSON сериализации
        serializable_result = self._convert_to_serializable(result)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, ensure_ascii=False, indent=2)
        
        if self.verbose:
            print(f"\nРезультат сохранён: {output_path}")
        
        return result
    
    @staticmethod
    def _convert_to_serializable(obj):
        """Конвертирует numpy типы в стандартные Python типы для JSON"""
        if isinstance(obj, dict):
            return {k: SmartOCR._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [SmartOCR._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj


# ============================================================================
# ЧАСТЬ 8: КРАСИВЫЙ ВЫВОД РЕЗУЛЬТАТОВ
# ============================================================================

def print_result(result: Dict):
    """Красивый вывод результата"""
    doc_type = result.get('document_type', 'UNKNOWN')
    fields = result.get('fields', {})
    raw_ocr = result.get('raw_ocr', {})
    accepted = result.get('accepted', True)
    confidence = result.get('confidence', 0)
    
    doc_names = {
        'INTPASSPORT': 'Внутренний паспорт РФ',
        'EXTPASSPORT': 'Загранпаспорт РФ',
        'DL': 'Водительское удостоверение',
        'SNILS': 'СНИЛС',
    }
    
    print("\n" + "=" * 70)
    print(f"  РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ")
    print("=" * 70)
    
    # Статус принятия
    if accepted:
        print(f"  ✓ ИЗОБРАЖЕНИЕ ПРИНЯТО")
    else:
        print(f"  ✗ ИЗОБРАЖЕНИЕ ОТКЛОНЕНО")
    
    # Уверенность с цветовой индикацией
    conf_bar = "█" * int(confidence / 5) + "░" * (20 - int(confidence / 5))
    min_conf = result.get('min_confidence', 70)
    print(f"  Уверенность: [{conf_bar}] {confidence:.1f}% (мин: {min_conf}%)")
    
    print(f"  Тип документа: {doc_names.get(doc_type, doc_type)}")
    print(f"  Найдено полей: {result.get('detected_fields', 0)}")
    print(f"  Время обработки: {result.get('processing_time', 0)}с")
    print("=" * 70)
    
    # Если отклонено — показываем рекомендации
    if not accepted:
        print("\n  ⚠️  РЕКОМЕНДАЦИИ:")
        print("  " + "-" * 40)
        recommendation = result.get('recommendation', 'Загрузите изображение лучшего качества')
        print(f"  {recommendation}")
        
        # Детали качества
        quality = result.get('quality_details', {})
        if quality:
            print("\n  ДЕТАЛИ КАЧЕСТВА:")
            print("  " + "-" * 40)
            img_q = quality.get('image', {})
            det_q = quality.get('detection', {})
            print(f"  Резкость:      {img_q.get('sharpness', 0):5.1f}%")
            print(f"  Контраст:      {img_q.get('contrast', 0):5.1f}%")
            print(f"  Яркость:       {img_q.get('brightness', 0):5.1f}%")
            print(f"  Шум:           {img_q.get('noise', 0):5.1f}%")
            print(f"  Детекция:      {det_q.get('detection', 0):5.1f}%")
            print(f"  Угол:          {quality.get('angle_confidence', 0):5.1f}%")
        
        print("\n" + "=" * 70)
        print("  Пожалуйста, загрузите новое изображение лучшего качества.")
        print("  Или используйте --force для принудительной обработки.")
        print("=" * 70)
        return
    
    if doc_type == 'INTPASSPORT':
        print("\n  ДАННЫЕ ПАСПОРТА:")
        print("  " + "-" * 40)
        field_order = [
            ('series', 'Серия'), ('number', 'Номер'),
            ('surname', 'Фамилия'), ('name', 'Имя'), ('patronymic', 'Отчество'),
            ('birth_date', 'Дата рождения'), ('birth_place', 'Место рождения'),
            ('sex', 'Пол'), ('issue_date', 'Дата выдачи'),
            ('department_code', 'Код подразделения'), ('issued_by', 'Кем выдан'),
        ]
        for key, name in field_order:
            value = fields.get(key, '—')
            print(f"  {name:20s}: {value}")
    
    elif doc_type == 'EXTPASSPORT':
        print("\n  РУССКИЕ ДАННЫЕ:")
        print("  " + "-" * 40)
        for key, name in [('surname_ru', 'Фамилия'), ('name_ru', 'Имя'), 
                          ('patronymic_ru', 'Отчество'), ('birth_place_ru', 'Место рождения')]:
            print(f"  {name:20s}: {fields.get(key, '—')}")
        
        print("\n  АНГЛИЙСКИЕ ДАННЫЕ:")
        print("  " + "-" * 40)
        for key, name in [('surname_en', 'Surname'), ('name_en', 'Name'),
                          ('patronymic_en', 'Middle name'), ('birth_place_en', 'Birth place')]:
            print(f"  {name:20s}: {fields.get(key, '—')}")
        
        print("\n  ОБЩИЕ ДАННЫЕ:")
        print("  " + "-" * 40)
        for key, name in [('passport_number', 'Номер паспорта'), ('birth_date', 'Дата рождения'),
                          ('issue_date', 'Дата выдачи'), ('expiration_date', 'Срок действия'),
                          ('department_code', 'Код подразделения')]:
            print(f"  {name:20s}: {fields.get(key, '—')}")
    
    elif doc_type == 'DL':
        print("\n  ДАННЫЕ ВОДИТЕЛЬСКОГО УДОСТОВЕРЕНИЯ:")
        print("  " + "-" * 40)
        for key, name in [('last_name_ru', 'Фамилия'), ('first_name_ru', 'Имя'),
                          ('middle_name_ru', 'Отчество'), ('license_number', 'Номер ВУ'),
                          ('driver_class', 'Категории'), ('birth_date', 'Дата рождения'),
                          ('issue_date', 'Дата выдачи'), ('expiration_date', 'Срок действия')]:
            print(f"  {name:20s}: {fields.get(key, '—')}")
    
    elif doc_type == 'SNILS':
        print("\n  ДАННЫЕ СНИЛС:")
        print("  " + "-" * 40)
        for key, name in [('surname', 'Фамилия'), ('name', 'Имя'), ('patronymic', 'Отчество'),
                          ('snils_number', 'Номер СНИЛС'), ('birth_date', 'Дата рождения'),
                          ('birth_place', 'Место рождения'), ('sex', 'Пол'),
                          ('issue_date', 'Дата регистрации')]:
            print(f"  {name:20s}: {fields.get(key, '—')}")
    
    else:
        print("\n  ВСЕ ПОЛЯ:")
        print("  " + "-" * 40)
        for key, value in fields.items():
            print(f"  {key:25s}: {value}")
    
    # Сырые данные OCR
    if raw_ocr:
        print("\n" + "=" * 70)
        print("  СЫРЫЕ ДАННЫЕ OCR (до конвертации)")
        print("=" * 70)
        for key, value in raw_ocr.items():
            print(f"  {key:30s}: {value}")
    
    print("\n" + "=" * 70)


# ============================================================================
# ЧАСТЬ 9: CLI ИНТЕРФЕЙС
# ============================================================================

def convert_to_serializable(obj):
    """Конвертирует numpy типы в стандартные Python типы для JSON"""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Smart OCR — Интеллектуальная система распознавания российских документов',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python smart_ocr.py image.jpg                    # Базовое распознавание
  python smart_ocr.py image.jpg --ensemble         # С ensemble OCR (точнее, но медленнее)
  python smart_ocr.py image.jpg --output out.json  # Сохранить в указанный файл
  python smart_ocr.py image.jpg --debug            # Сохранить отладочные изображения
  python smart_ocr.py image.jpg --no-preprocessing # Без улучшенной предобработки
  python smart_ocr.py image.jpg --quiet            # Минимальный вывод

Поддерживаемые документы:
  - Внутренний паспорт РФ (INTPASSPORT)
  - Загранпаспорт (EXTPASSPORT)
  - Водительское удостоверение (DL)
  - СНИЛС (SNILS)
        """
    )
    
    parser.add_argument('image', help='Путь к изображению документа')
    parser.add_argument('-o', '--output', help='Путь для сохранения результата (JSON)')
    parser.add_argument('--debug', action='store_true', 
                        help='Сохранить отладочные изображения')
    parser.add_argument('--ensemble', action='store_true',
                        help='Использовать ensemble OCR (EasyOCR + PaddleOCR)')
    parser.add_argument('--no-preprocessing', action='store_true',
                        help='Отключить улучшенную предобработку')
    parser.add_argument('--no-postprocessing', action='store_true',
                        help='Отключить постобработку и валидацию')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Минимальный вывод')
    parser.add_argument('--json', action='store_true',
                        help='Вывести только JSON результат')
    parser.add_argument('--format', choices=['ONNX', 'OpenVINO', 'TFlite'],
                        default='ONNX', help='Формат моделей (default: ONNX)')
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu',
                        help='Устройство для inference (default: cpu)')
    parser.add_argument('--monitor-network', action='store_true',
                        help='Мониторинг сетевых запросов (для безопасности)')
    parser.add_argument('--block-network', action='store_true',
                        help='Блокировать ВСЕ сетевые запросы')
    parser.add_argument('--test-network', action='store_true',
                        help='Тест мониторинга сети (делает тестовый запрос)')
    parser.add_argument('--min-confidence', type=float, default=70.0,
                        help='Минимальная уверенность для принятия изображения (0-100, default: 70)')
    parser.add_argument('--force', action='store_true',
                        help='Принудительная обработка даже при низком качестве')
    
    args = parser.parse_args()
    
    # Включаем мониторинг сети если запрошено
    if args.monitor_network or args.block_network or args.test_network:
        NetworkMonitor.enable(block_all=args.block_network, verbose=not args.quiet)
        
        # Тест мониторинга
        if args.test_network:
            NetworkMonitor.test_monitoring()
            NetworkMonitor.print_summary()
            print("Тест завершён. Продолжаем обработку...\n")
    
    # Проверка файла
    if not Path(args.image).exists():
        print(f"Ошибка: файл не найден: {args.image}")
        sys.exit(1)
    
    try:
        # Создание OCR
        ocr = SmartOCR(
            model_format=args.format,
            device=args.device,
            verbose=not args.quiet and not args.json,
            use_preprocessing=not args.no_preprocessing,
            use_postprocessing=not args.no_postprocessing,
            use_ensemble=args.ensemble
        )
        
        # Устанавливаем порог уверенности
        ocr._quality_assessor.min_confidence = args.min_confidence
        
        # Обработка
        if args.output:
            result = ocr.process_and_save(args.image, args.output, debug=args.debug,
                                          skip_quality_check=args.force)
        else:
            result = ocr.process(args.image, debug_save=args.debug, 
                                skip_quality_check=args.force)
            
            # Сохраняем по умолчанию
            default_output = str(Path(args.image).with_suffix('.smart_result.json'))
            with open(default_output, 'w', encoding='utf-8') as f:
                json.dump(convert_to_serializable(result), f, ensure_ascii=False, indent=2)
            
            if not args.quiet and not args.json:
                print(f"\nРезультат сохранён: {default_output}")
        
        # Вывод
        if args.json:
            print(json.dumps(convert_to_serializable(result), ensure_ascii=False, indent=2))
        elif not args.quiet:
            print_result(result)
        
        # Код возврата для отклонённых изображений
        if not result.get('accepted', True):
            sys.exit(2)  # Код 2 = качество недостаточное
        
        # Сводка по сетевым запросам
        if args.monitor_network or args.block_network:
            NetworkMonitor.print_summary()
            if not NetworkMonitor.is_safe():
                print("⚠️  ВНИМАНИЕ: Обнаружены запросы к внешним серверам!")
        
    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()
        
        # Всё равно показываем сводку по сети
        if args.monitor_network or args.block_network:
            NetworkMonitor.print_summary()
        
        sys.exit(1)


if __name__ == "__main__":
    main()
