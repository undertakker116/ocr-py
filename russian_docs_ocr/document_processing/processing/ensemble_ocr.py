"""
Ensemble OCR с использованием нескольких движков.
Объединяет результаты собственной модели, EasyOCR и PaddleOCR.
"""

import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
from collections import Counter
import difflib


class EnsembleOCR:
    """Ensemble OCR с голосованием между несколькими движками"""
    
    def __init__(self, 
                 use_easyocr: bool = True,
                 use_paddleocr: bool = True,
                 use_internal: bool = True,
                 lang: str = 'rus'):
        self.use_easyocr = use_easyocr
        self.use_paddleocr = use_paddleocr
        self.use_internal = use_internal
        self.lang = lang
        
        self._easyocr_reader = None
        self._paddleocr = None
        self._internal_ocr = None
    
    def _init_easyocr(self):
        """Ленивая инициализация EasyOCR"""
        if self._easyocr_reader is None and self.use_easyocr:
            try:
                import easyocr
                langs = ['ru', 'en'] if self.lang == 'rus' else ['en']
                self._easyocr_reader = easyocr.Reader(langs, gpu=False)
            except ImportError:
                print("[!] EasyOCR не установлен, пропускаем")
                self.use_easyocr = False
            except Exception as e:
                print(f"[!] Ошибка инициализации EasyOCR: {e}")
                self.use_easyocr = False

    def _init_paddleocr(self):
        """Ленивая инициализация PaddleOCR"""
        if self._paddleocr is None and self.use_paddleocr:
            try:
                from paddleocr import PaddleOCR
                lang = 'ru' if self.lang == 'rus' else 'en'
                self._paddleocr = PaddleOCR(
                    use_angle_cls=False,
                    lang=lang,
                    show_log=False,
                    use_gpu=False
                )
            except ImportError:
                print("[!] PaddleOCR не установлен, пропускаем")
                self.use_paddleocr = False
            except Exception as e:
                print(f"[!] Ошибка инициализации PaddleOCR: {e}")
                self.use_paddleocr = False
    
    def set_internal_ocr(self, ocr_model):
        """Устанавливает внутреннюю OCR модель"""
        self._internal_ocr = ocr_model
    
    def _ocr_easyocr(self, image: np.ndarray) -> Tuple[str, float]:
        """OCR через EasyOCR"""
        self._init_easyocr()
        if not self.use_easyocr or self._easyocr_reader is None:
            return "", 0.0
        
        try:
            # EasyOCR ожидает BGR или grayscale
            if len(image.shape) == 3:
                img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                img = image
            
            results = self._easyocr_reader.readtext(img)
            if results:
                texts = [r[1] for r in results]
                confidences = [r[2] for r in results]
                text = ' '.join(texts)
                avg_conf = np.mean(confidences) if confidences else 0.0
                return text, avg_conf
        except Exception as e:
            print(f"[!] Ошибка EasyOCR: {e}")
        
        return "", 0.0
    
    def _ocr_paddleocr(self, image: np.ndarray) -> Tuple[str, float]:
        """OCR через PaddleOCR"""
        self._init_paddleocr()
        if not self.use_paddleocr or self._paddleocr is None:
            return "", 0.0
        
        try:
            # PaddleOCR ожидает BGR
            if len(image.shape) == 3:
                img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            results = self._paddleocr.ocr(img, cls=False)
            if results and results[0]:
                texts = []
                confidences = []
                for line in results[0]:
                    if line and len(line) >= 2:
                        texts.append(line[1][0])
                        confidences.append(line[1][1])
                text = ' '.join(texts)
                avg_conf = np.mean(confidences) if confidences else 0.0
                return text, avg_conf
        except Exception as e:
            print(f"[!] Ошибка PaddleOCR: {e}")
        
        return "", 0.0

    def _ocr_internal(self, image: np.ndarray) -> Tuple[str, float]:
        """OCR через внутреннюю модель"""
        if not self.use_internal or self._internal_ocr is None:
            return "", 0.0
        
        try:
            model_name = self._internal_ocr.model_name
            result = self._internal_ocr.predict(image)
            text = result[model_name]['ocr_output']
            # Внутренняя модель не возвращает confidence, ставим среднее
            return text, 0.7
        except Exception as e:
            print(f"[!] Ошибка внутренней OCR: {e}")
        
        return "", 0.0
    
    def recognize(self, image: np.ndarray) -> Dict[str, any]:
        """
        Распознавание с ensemble
        
        Returns:
            dict с ключами:
                - text: лучший результат
                - confidence: уверенность
                - all_results: все результаты от разных движков
                - method: какой метод выбран
        """
        results = []
        
        # Собираем результаты от всех движков
        if self.use_internal:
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
            return {
                'text': '',
                'confidence': 0.0,
                'all_results': [],
                'method': 'none'
            }
        
        # Выбираем лучший результат
        best_text, best_conf, best_method = self._vote(results)
        
        return {
            'text': best_text,
            'confidence': best_conf,
            'all_results': results,
            'method': best_method
        }
    
    def _vote(self, results: List[Tuple[str, str, float]]) -> Tuple[str, float, str]:
        """Голосование между результатами"""
        if len(results) == 1:
            return results[0][1], results[0][2], results[0][0]
        
        # Нормализуем тексты для сравнения
        normalized = [(m, t.upper().strip(), c) for m, t, c in results]
        
        # Если все результаты одинаковые - возвращаем с максимальной уверенностью
        texts = [t for _, t, _ in normalized]
        if len(set(texts)) == 1:
            best_idx = np.argmax([c for _, _, c in normalized])
            return results[best_idx][1], 0.95, results[best_idx][0]
        
        # Ищем наиболее похожие результаты
        similarity_scores = []
        for i, (m1, t1, c1) in enumerate(normalized):
            score = c1
            for j, (m2, t2, c2) in enumerate(normalized):
                if i != j:
                    sim = difflib.SequenceMatcher(None, t1, t2).ratio()
                    score += sim * c2
            similarity_scores.append((i, score))
        
        # Выбираем с максимальным score
        best_idx = max(similarity_scores, key=lambda x: x[1])[0]
        return results[best_idx][1], results[best_idx][2], results[best_idx][0]


class SmartOCR:
    """
    Умный OCR с автоматическим выбором стратегии.
    Использует ensemble только когда уверенность низкая.
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.7,
                 use_ensemble_fallback: bool = True):
        self.confidence_threshold = confidence_threshold
        self.use_ensemble_fallback = use_ensemble_fallback
        
        self._internal_ocr_ru = None
        self._internal_ocr_en = None
        self._ensemble_ru = None
        self._ensemble_en = None
    
    def set_internal_ocr(self, ocr_ru, ocr_en):
        """Устанавливает внутренние OCR модели"""
        self._internal_ocr_ru = ocr_ru
        self._internal_ocr_en = ocr_en
        
        if self.use_ensemble_fallback:
            self._ensemble_ru = EnsembleOCR(lang='rus')
            self._ensemble_ru.set_internal_ocr(ocr_ru)
            
            self._ensemble_en = EnsembleOCR(lang='eng')
            self._ensemble_en.set_internal_ocr(ocr_en)
    
    def recognize(self, image: np.ndarray, field_name: str, lang: str = 'rus') -> Dict[str, any]:
        """
        Распознавание с умным выбором стратегии
        
        Args:
            image: изображение для распознавания
            field_name: имя поля (для контекста)
            lang: язык ('rus' или 'eng')
        
        Returns:
            dict с результатом
        """
        # Сначала пробуем внутреннюю модель
        internal_ocr = self._internal_ocr_ru if lang == 'rus' else self._internal_ocr_en
        
        if internal_ocr is None:
            return {'text': '', 'confidence': 0.0, 'method': 'none'}
        
        try:
            model_name = internal_ocr.model_name
            result = internal_ocr.predict(image)
            text = result[model_name]['ocr_output']
            
            # Оцениваем качество результата
            confidence = self._estimate_confidence(text, field_name)
            
            # Если уверенность высокая - возвращаем
            if confidence >= self.confidence_threshold:
                return {
                    'text': text,
                    'confidence': confidence,
                    'method': 'internal'
                }
            
            # Иначе используем ensemble
            if self.use_ensemble_fallback:
                ensemble = self._ensemble_ru if lang == 'rus' else self._ensemble_en
                if ensemble:
                    ensemble_result = ensemble.recognize(image)
                    if ensemble_result['confidence'] > confidence:
                        return ensemble_result
            
            return {
                'text': text,
                'confidence': confidence,
                'method': 'internal'
            }
            
        except Exception as e:
            print(f"[!] Ошибка SmartOCR: {e}")
            return {'text': '', 'confidence': 0.0, 'method': 'error'}
    
    def _estimate_confidence(self, text: str, field_name: str) -> float:
        """Оценка уверенности на основе эвристик"""
        if not text:
            return 0.0
        
        confidence = 0.7  # Базовая уверенность
        
        field_lower = field_name.lower()
        
        # Проверки для дат
        if 'date' in field_lower:
            if len(text) == 8 and text.isdigit():
                confidence = 0.9
            elif '.' in text and len(text.replace('.', '')) == 8:
                confidence = 0.85
        
        # Проверки для номеров
        if 'licence_number' in field_lower or 'number' in field_lower:
            digits = sum(c.isdigit() for c in text)
            if digits >= 6:
                confidence = 0.85
        
        # Проверки для имён
        if any(x in field_lower for x in ['name', 'last', 'first', 'middle']):
            if text.isalpha() or all(c.isalpha() or c == '-' for c in text):
                confidence = 0.85
        
        return confidence
