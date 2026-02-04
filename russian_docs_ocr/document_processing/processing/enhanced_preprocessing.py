"""
Улучшенная предобработка изображений для OCR.
Включает бинаризацию, deskew, шумоподавление.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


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
        # Конвертация в grayscale если нужно
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # 1. Улучшение контраста
        if self.use_contrast_enhancement:
            gray = self._enhance_contrast(gray)
        
        # 2. Шумоподавление
        if self.use_denoising:
            gray = self._denoise(gray)
        
        # 3. Бинаризация
        if self.use_binarization:
            gray = self._binarize(gray)
        
        # 4. Исправление наклона
        if self.use_deskew:
            gray = self._deskew(gray)
        
        return gray
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Улучшение контраста с помощью CLAHE"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Шумоподавление"""
        return cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """Адаптивная бинаризация"""
        # Пробуем адаптивную бинаризацию
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return binary
    
    def _deskew(self, image: np.ndarray, max_angle: float = 5.0) -> np.ndarray:
        """Исправление небольшого наклона текста"""
        # Находим контуры текста
        coords = np.column_stack(np.where(image < 128))
        
        if len(coords) < 100:
            return image
        
        # Определяем угол наклона
        try:
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            
            # Нормализация угла
            if angle < -45:
                angle = 90 + angle
            elif angle > 45:
                angle = angle - 90
            
            # Применяем поворот только если угол в допустимых пределах
            if abs(angle) > 0.5 and abs(angle) < max_angle:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(
                    image, M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
        except Exception:
            pass
        
        return image

    def process_for_ocr(self, image: np.ndarray, target_height: int = 31, 
                        target_width: int = 200) -> np.ndarray:
        """Полная обработка для OCR с ресайзом"""
        # Предобработка
        processed = self.process(image)
        
        # Ресайз с сохранением пропорций
        h, w = processed.shape[:2]
        new_h = target_height
        ratio = new_h / float(h)
        new_w = int(w * ratio)
        
        if new_w > target_width:
            new_w = target_width
            ratio = new_w / float(w)
            new_h = int(h * ratio)
        
        resized = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Padding до целевого размера
        color_value = int(processed[-1][-1]) if processed.size > 0 else 255
        padded = cv2.copyMakeBorder(
            resized, 0, target_height - new_h, 0, target_width - new_w,
            borderType=cv2.BORDER_CONSTANT, value=color_value
        )
        
        return padded


class MultiScalePreprocessing:
    """Предобработка с несколькими масштабами для ensemble"""
    
    def __init__(self):
        self.preprocessors = [
            EnhancedPreprocessing(use_binarization=True, use_deskew=True),
            EnhancedPreprocessing(use_binarization=False, use_deskew=True),
            EnhancedPreprocessing(use_binarization=True, use_deskew=False),
        ]
    
    def get_variants(self, image: np.ndarray) -> list:
        """Возвращает несколько вариантов предобработки"""
        variants = []
        for prep in self.preprocessors:
            variants.append(prep.process(image))
        return variants
