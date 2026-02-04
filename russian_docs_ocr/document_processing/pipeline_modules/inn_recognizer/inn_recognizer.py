#!/usr/bin/env python3
"""
Распознавание российских документов ИНН
Максимальная версия: PaddleOCR + EasyOCR вместе
Для Linux/Windows с полной поддержкой PaddlePaddle

Интегрировано в проект russian_docs_ocr
"""

import cv2
import numpy as np
import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings

# Подавляем предупреждения
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*pin_memory.*")


class INNRecognizer:
    """Класс для распознавания документов ИНН"""
    
    def __init__(self, use_paddle: bool = True, use_easy: bool = True, verbose: bool = True):
        """
        Инициализация распознавателя ИНН
        
        Args:
            use_paddle: использовать PaddleOCR
            use_easy: использовать EasyOCR
            verbose: выводить информацию о процессе
        """
        self.use_paddle = use_paddle
        self.use_easy = use_easy
        self.verbose = verbose
        
        self.paddle_ocr = None
        self.easy_reader = None
        
        if self.verbose:
            print("Инициализация OCR систем для ИНН...")
        
        self._init_ocr_engines()
    
    def _init_ocr_engines(self):
        """Инициализация OCR движков"""
        if self.use_paddle:
            try:
                if self.verbose:
                    print("Загрузка PaddleOCR...")
                from paddleocr import PaddleOCR
                self.paddle_ocr = PaddleOCR(lang='ru', use_angle_cls=True, show_log=False)
            except Exception as e:
                if self.verbose:
                    print(f"[!] PaddleOCR недоступен: {e}")
                self.use_paddle = False
        
        if self.use_easy:
            try:
                if self.verbose:
                    print("Загрузка EasyOCR...")
                import easyocr
                self.easy_reader = easyocr.Reader(['ru', 'en'], gpu=False, verbose=False)
            except Exception as e:
                if self.verbose:
                    print(f"[!] EasyOCR недоступен: {e}")
                self.use_easy = False
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Предобработка изображения
        
        Args:
            image_path: путь к изображению
            
        Returns:
            Предобработанное изображение
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Увеличение контраста
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Бинаризация
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Удаление шума
        denoised = cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)
        
        return denoised
    
    def extract_text_paddle(self, image_path: str) -> List[Tuple[str, List, float]]:
        """
        Извлечение текста с помощью PaddleOCR
        
        Args:
            image_path: путь к изображению
            
        Returns:
            Список кортежей (текст, bbox, уверенность)
        """
        if not self.use_paddle or self.paddle_ocr is None:
            return []
        
        try:
            result = self.paddle_ocr.ocr(image_path, cls=True)
            extracted = []
            
            if result and result[0]:
                for line in result[0]:
                    text = line[1][0]
                    confidence = line[1][1]
                    bbox = line[0]
                    extracted.append((text, bbox, confidence))
            
            return extracted
        except Exception as e:
            if self.verbose:
                print(f"[!] Ошибка PaddleOCR: {e}")
            return []
    
    def extract_text_easy(self, image_path: str) -> List[Tuple[str, List, float]]:
        """
        Извлечение текста с помощью EasyOCR
        
        Args:
            image_path: путь к изображению
            
        Returns:
            Список кортежей (текст, bbox, уверенность)
        """
        if not self.use_easy or self.easy_reader is None:
            return []
        
        try:
            result = self.easy_reader.readtext(image_path, detail=1)
            extracted = []
            
            for detection in result:
                text = detection[1]
                confidence = detection[2]
                bbox = detection[0]
                extracted.append((text, bbox, confidence))
            
            return extracted
        except Exception as e:
            if self.verbose:
                print(f"[!] Ошибка EasyOCR: {e}")
            return []
    
    def combine_results(self, paddle_results: List[Tuple], 
                       easy_results: List[Tuple]) -> List[Tuple[str, List, float]]:
        """
        Комбинирование результатов двух OCR - выбираем лучшие
        
        Args:
            paddle_results: результаты PaddleOCR
            easy_results: результаты EasyOCR
            
        Returns:
            Объединённые результаты
        """
        combined = {}
        
        # Добавляем PaddleOCR результаты
        for text, bbox, conf in paddle_results:
            key = re.sub(r'\s+', '', text.lower().strip())
            if key:
                combined[key] = {
                    'text': text,
                    'bbox': bbox,
                    'conf': conf,
                    'source': 'paddle'
                }
        
        # Добавляем EasyOCR результаты (перезаписываем если уверенность выше)
        for text, bbox, conf in easy_results:
            key = re.sub(r'\s+', '', text.lower().strip())
            if key:
                if key not in combined or combined[key]['conf'] < conf:
                    combined[key] = {
                        'text': text,
                        'bbox': bbox,
                        'conf': conf,
                        'source': 'easy'
                    }
        
        # Преобразуем обратно в список
        result = [(v['text'], v['bbox'], v['conf']) for v in combined.values()]
        
        # Сортируем по вертикальной позиции (сверху вниз)
        result.sort(key=lambda x: self._get_y_position(x[1]))
        
        return result
    
    def _get_y_position(self, bbox) -> float:
        """
        Получить Y координату для сортировки
        
        Args:
            bbox: bounding box
            
        Returns:
            Y координата
        """
        if isinstance(bbox, list):
            return bbox[0][1] if len(bbox) > 0 else 0
        return 0
    
    def extract_text(self, image_path: str) -> List[Tuple[str, List, float]]:
        """
        Извлечение текста с комбинацией обоих OCR
        
        Args:
            image_path: путь к изображению
            
        Returns:
            Список распознанного текста
        """
        # Распознаем оригинал обоими движками
        if self.verbose:
            print("Распознавание с PaddleOCR...")
        paddle_orig = self.extract_text_paddle(image_path)
        
        if self.verbose:
            print("Распознавание с EasyOCR...")
        easy_orig = self.extract_text_easy(image_path)
        
        # Распознаем предобработанное изображение
        if self.verbose:
            print("Предобработка и повторное распознавание...")
        preprocessed = self.preprocess_image(image_path)
        temp_path = 'temp_preprocessed.png'
        cv2.imwrite(temp_path, preprocessed)
        
        paddle_prep = self.extract_text_paddle(temp_path)
        easy_prep = self.extract_text_easy(temp_path)
        
        # Комбинируем все результаты
        all_paddle = paddle_orig + paddle_prep
        all_easy = easy_orig + easy_prep
        combined = self.combine_results(all_paddle, all_easy)
        
        return combined
    
    def validate_inn(self, inn: str) -> bool:
        """
        Проверка контрольной суммы ИНН (12 цифр)
        
        Args:
            inn: строка с ИНН
            
        Returns:
            True если ИНН валиден
        """
        if len(inn) != 12:
            return False
        
        try:
            coefficients_11 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
            check_sum_11 = sum(int(inn[i]) * coefficients_11[i] for i in range(10)) % 11 % 10
            
            coefficients_12 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
            check_sum_12 = sum(int(inn[i]) * coefficients_12[i] for i in range(11)) % 11 % 10
            
            return int(inn[10]) == check_sum_11 and int(inn[11]) == check_sum_12
        except:
            return False
    
    def extract_inn(self, text_data: List[Tuple[str, List, float]]) -> Optional[str]:
        """
        Извлечение ИНН - ищем после слова 'ИНН' или 'присвоением'
        
        Args:
            text_data: список распознанного текста
            
        Returns:
            ИНН или None
        """
        for i, (text, bbox, conf) in enumerate(text_data):
            text_lower = text.lower()
            
            # Ищем "с присвоением" или просто "ИНН"
            if 'присвоением' in text_lower or (text_lower.strip() == 'инн'):
                # ИНН идет в следующей строке
                if i + 1 < len(text_data):
                    inn_text = text_data[i + 1][0]
                    # Убираем все кроме цифр
                    digits = re.findall(r'\d', inn_text)
                    if len(digits) >= 12:
                        inn_candidate = ''.join(digits[:12])
                        if self.validate_inn(inn_candidate):
                            return inn_candidate
                        else:
                            return inn_candidate  # Возвращаем даже если не валидный
        
        return None
    
    def extract_fio(self, text_data: List[Tuple[str, List, float]]) -> Dict[str, str]:
        """
        Извлечение ФИО - ищем после фразы 'подтверждает, что'
        
        Args:
            text_data: список распознанного текста
            
        Returns:
            Словарь с ФИО
        """
        fio = {'фамилия': '', 'имя': '', 'отчество': ''}
        
        # Ищем ключевую фразу "подтверждает, что"
        for i, (text, bbox, conf) in enumerate(text_data):
            if 'подтверждает' in text.lower() and 'что' in text.lower():
                # ФИО идет в следующей строке
                if i + 1 < len(text_data):
                    fio_text = text_data[i + 1][0].strip()
                    # Ищем 3 слова на русском
                    words = re.findall(r'[А-ЯЁ][а-яё]+', fio_text)
                    if len(words) >= 3:
                        fio['фамилия'] = words[0]
                        fio['имя'] = words[1]
                        fio['отчество'] = words[2]
                        return fio
                    elif len(words) == 1:
                        # Может быть разбито на несколько строк
                        fio['фамилия'] = words[0]
                        if i + 2 < len(text_data):
                            name_text = text_data[i + 2][0].strip()
                            name_words = re.findall(r'[А-ЯЁ][а-яё]+', name_text)
                            if name_words:
                                fio['имя'] = name_words[0]
                            if i + 3 < len(text_data):
                                patr_text = text_data[i + 3][0].strip()
                                patr_words = re.findall(r'[А-ЯЁ][а-яё]+', patr_text)
                                if patr_words:
                                    fio['отчество'] = patr_words[0]
                        return fio
        
        return fio
    
    def extract_gender(self, text_data: List[Tuple[str, List, float]]) -> Optional[str]:
        """
        Извлечение пола - ищем после слова 'ПОЛ'
        
        Args:
            text_data: список распознанного текста
            
        Returns:
            Пол или None
        """
        for i, (text, bbox, conf) in enumerate(text_data):
            if text.strip().upper() == 'ПОЛ':
                # Пол идет в следующей строке
                if i + 1 < len(text_data):
                    gender_text = text_data[i + 1][0].strip().lower()
                    if 'муж' in gender_text:
                        return 'Мужской'
                    elif 'жен' in gender_text:
                        return 'Женский'
        
        return None
    
    def extract_birth_date(self, text_data: List[Tuple[str, List, float]]) -> Optional[str]:
        """
        Извлечение даты рождения - ищем после 'дата рождения'
        
        Args:
            text_data: список распознанного текста
            
        Returns:
            Дата рождения или None
        """
        months_map = {
            'января': '01', 'февраля': '02', 'марта': '03', 'апреля': '04',
            'мая': '05', 'июня': '06', 'июля': '07', 'августа': '08',
            'сентября': '09', 'октября': '10', 'ноября': '11', 'декабря': '12'
        }
        
        for i, (text, bbox, conf) in enumerate(text_data):
            if 'дата' in text.lower() and 'рожд' in text.lower():
                # Дата идет в следующей строке
                if i + 1 < len(text_data):
                    date_text = text_data[i + 1][0].strip()
                    
                    # Числовой формат
                    match = re.search(r'(\d{2})[./](\d{2})[./](\d{4})', date_text)
                    if match:
                        day, month, year = match.groups()
                        try:
                            date_obj = datetime(int(year), int(month), int(day))
                            if 1900 <= date_obj.year <= datetime.now().year:
                                return f"{day}.{month}.{year}"
                        except ValueError:
                            pass
                    
                    # Текстовый формат
                    match = re.search(
                        r'(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+(\d{4})',
                        date_text, re.IGNORECASE
                    )
                    if match:
                        day, month_text, year = match.groups()
                        month = months_map.get(month_text.lower())
                        if month:
                            return f"{day.zfill(2)}.{month}.{year}"
        
        return None
    
    def extract_birth_place(self, text_data: List[Tuple[str, List, float]]) -> Optional[str]:
        """
        Извлечение места рождения - ищем после 'место рождения'
        
        Args:
            text_data: список распознанного текста
            
        Returns:
            Место рождения или None
        """
        for i, (text, bbox, conf) in enumerate(text_data):
            if 'место' in text.lower() and 'рожд' in text.lower():
                # Место идет в следующей строке
                if i + 1 < len(text_data):
                    place_text = text_data[i + 1][0].strip()
                    # Проверяем что это не служебное слово
                    stop_words = ['поставлен', 'налоговым', 'присвоением', 'инн', 'кодексом']
                    if not any(sw in place_text.lower() for sw in stop_words):
                        if re.search(r'[А-ЯЁа-яё]', place_text):
                            return place_text
        
        return None
    
    def recognize(self, image_path: str) -> Dict:
        """
        Основной метод распознавания
        
        Args:
            image_path: путь к изображению
            
        Returns:
            Словарь с результатами распознавания
        """
        if self.verbose:
            print(f"\nРаспознавание: {image_path}")
        
        # OCR с комбинацией обоих движков
        if self.verbose:
            print("Извлечение текста (PaddleOCR + EasyOCR)...")
        text_data = self.extract_text(image_path)
        text_lines = [text for text, _, _ in text_data]
        
        if self.verbose:
            print(f"Найдено строк текста: {len(text_lines)}")
        
        # Извлечение полей
        if self.verbose:
            print("Извлечение полей...")
        
        result = {
            'ИНН': self.extract_inn(text_data),
            'ФИО': self.extract_fio(text_data),
            'пол': self.extract_gender(text_data),
            'дата_рождения': self.extract_birth_date(text_data),
            'место_рождения': self.extract_birth_place(text_data),
            'raw_text': text_lines,
            'confidence': float(np.mean([c for _, _, c in text_data])) if text_data else 0.0
        }
        
        return result
    
    def print_results(self, results: Dict):
        """
        Вывод результатов
        
        Args:
            results: словарь с результатами
        """
        print("\n" + "="*60)
        print("РЕЗУЛЬТАТЫ РАСПОЗНАВАНИЯ")
        print("="*60)
        print(f"\nИНН: {results['ИНН'] or '❌ Не найден'}")
        print("\nФИО:")
        print(f"  Фамилия: {results['ФИО']['фамилия'] or '❌'}")
        print(f"  Имя: {results['ФИО']['имя'] or '❌'}")
        print(f"  Отчество: {results['ФИО']['отчество'] or '❌'}")
        print(f"\nПол: {results['пол'] or '❌'}")
        print(f"Дата рождения: {results['дата_рождения'] or '❌'}")
        print(f"Место рождения: {results['место_рождения'] or '❌'}")
        print(f"\nУверенность: {results['confidence']:.1%}")
        print("\n" + "="*60)
