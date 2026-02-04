"""
Улучшенная постобработка OCR результатов.
Включает валидацию форматов, исправление смешения алфавитов, beam search.
"""

import re
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class AlphabetCorrector:
    """Исправление смешения кириллицы и латиницы"""
    
    # Похожие символы: латиница -> кириллица
    LAT_TO_CYR = {
        'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н',
        'K': 'К', 'M': 'М', 'O': 'О', 'P': 'Р', 'T': 'Т',
        'X': 'Х', 'Y': 'У', 'a': 'а', 'c': 'с', 'e': 'е',
        'o': 'о', 'p': 'р', 'x': 'х', 'y': 'у',
    }
    
    # Похожие символы: кириллица -> латиница
    CYR_TO_LAT = {v: k for k, v in LAT_TO_CYR.items()}
    
    # Цифры, похожие на буквы
    DIGIT_TO_CYR = {
        '0': 'О', '3': 'З', '6': 'Б', '8': 'В',
    }
    
    DIGIT_TO_LAT = {
        '0': 'O', '1': 'I', '5': 'S', '8': 'B',
    }
    
    CYR_TO_DIGIT = {v: k for k, v in DIGIT_TO_CYR.items()}
    LAT_TO_DIGIT = {v: k for k, v in DIGIT_TO_LAT.items()}
    
    @classmethod
    def to_cyrillic(cls, text: str) -> str:
        """Конвертирует латинские символы в кириллицу"""
        result = []
        for char in text:
            if char in cls.LAT_TO_CYR:
                result.append(cls.LAT_TO_CYR[char])
            else:
                result.append(char)
        return ''.join(result)

    @classmethod
    def to_latin(cls, text: str) -> str:
        """Конвертирует кириллические символы в латиницу"""
        result = []
        for char in text:
            if char in cls.CYR_TO_LAT:
                result.append(cls.CYR_TO_LAT[char])
            else:
                result.append(char)
        return ''.join(result)
    
    @classmethod
    def fix_digits_in_text(cls, text: str, expected_lang: str = 'rus') -> str:
        """Исправляет цифры, ошибочно распознанные как буквы в тексте"""
        if expected_lang == 'rus':
            mapping = cls.DIGIT_TO_CYR
        else:
            mapping = cls.DIGIT_TO_LAT
        
        result = []
        for char in text:
            if char in mapping:
                result.append(mapping[char])
            else:
                result.append(char)
        return ''.join(result)
    
    @classmethod
    def fix_letters_in_numbers(cls, text: str) -> str:
        """Исправляет буквы, ошибочно распознанные как цифры в числах"""
        mapping = {**cls.CYR_TO_DIGIT, **cls.LAT_TO_DIGIT}
        result = []
        for char in text:
            if char in mapping:
                result.append(mapping[char])
            else:
                result.append(char)
        return ''.join(result)


class FormatValidator:
    """Валидация и исправление форматов полей документов"""
    
    @staticmethod
    def validate_date(date_str: str) -> str:
        """Валидация и исправление даты в формате DD.MM.YYYY"""
        if not date_str:
            return date_str
        
        # Убираем лишние символы
        cleaned = date_str.replace(' ', '').replace('-', '.').replace('/', '.')
        
        # Исправляем буквы на цифры
        cleaned = AlphabetCorrector.fix_letters_in_numbers(cleaned)
        
        # Извлекаем только цифры и точки
        parts = cleaned.split('.')
        
        if len(parts) == 3:
            day, month, year = parts
            
            # Убираем нецифровые символы
            day = ''.join(c for c in day if c.isdigit())
            month = ''.join(c for c in month if c.isdigit())
            year = ''.join(c for c in year if c.isdigit())

            # Валидация дня
            if day and int(day) > 31:
                day, month = month, day  # Возможно перепутаны
            
            # Валидация месяца
            if month and int(month) > 12:
                if day and int(day) <= 12:
                    day, month = month, day
            
            # Валидация года
            if year:
                if len(year) == 2:
                    year = '19' + year if int(year) > 50 else '20' + year
                elif len(year) == 4:
                    if year[0] not in '12':
                        year = '1' + year[1:]
            
            # Форматирование
            day = day.zfill(2) if day else '01'
            month = month.zfill(2) if month else '01'
            year = year if year else '1900'
            
            return f"{day}.{month}.{year}"
        
        return date_str
    
    @staticmethod
    def validate_passport_number(number: str) -> str:
        """Валидация номера паспорта (серия + номер = 10 цифр)"""
        if not number:
            return number
        
        # Исправляем буквы на цифры
        cleaned = AlphabetCorrector.fix_letters_in_numbers(number)
        
        # Извлекаем только цифры
        digits = ''.join(c for c in cleaned if c.isdigit())
        
        if len(digits) >= 10:
            # Формат: XX XX XXXXXX
            return f"{digits[:2]} {digits[2:4]} {digits[4:10]}"
        
        return number
    
    @staticmethod
    def validate_department_code(code: str) -> str:
        """Валидация кода подразделения (XXX-XXX)"""
        if not code:
            return code
        
        # Исправляем буквы на цифры
        cleaned = AlphabetCorrector.fix_letters_in_numbers(code)
        
        # Извлекаем только цифры
        digits = ''.join(c for c in cleaned if c.isdigit())
        
        if len(digits) == 6:
            return f"{digits[:3]}-{digits[3:]}"
        
        return code

    @staticmethod
    def validate_snils(number: str) -> str:
        """Валидация номера СНИЛС (XXX-XXX-XXX XX)"""
        if not number:
            return number
        
        cleaned = AlphabetCorrector.fix_letters_in_numbers(number)
        digits = ''.join(c for c in cleaned if c.isdigit())
        
        if len(digits) == 11:
            return f"{digits[:3]}-{digits[3:6]}-{digits[6:9]} {digits[9:]}"
        
        return number
    
    @staticmethod
    def validate_driver_license(number: str) -> str:
        """Валидация номера водительского удостоверения"""
        if not number:
            return number
        
        cleaned = AlphabetCorrector.fix_letters_in_numbers(number)
        # Убираем пробелы для проверки
        digits = ''.join(c for c in cleaned if c.isdigit())
        
        if len(digits) == 10:
            return f"{digits[:2]} {digits[2:4]} {digits[4:]}"
        
        return number
    
    @staticmethod
    def validate_russian_name(name: str) -> str:
        """Валидация русского имени/фамилии"""
        if not name:
            return name
        
        # Конвертируем в кириллицу
        cleaned = AlphabetCorrector.to_cyrillic(name)
        
        # Исправляем цифры на похожие буквы
        cleaned = AlphabetCorrector.fix_digits_in_text(cleaned, 'rus')
        
        # Убираем лишние символы в начале
        cleaned = cleaned.lstrip('.-')
        
        # Первая буква заглавная
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:].upper()
        
        return cleaned
    
    @staticmethod
    def validate_english_name(name: str) -> str:
        """Валидация английского имени/фамилии"""
        if not name:
            return name
        
        # Конвертируем в латиницу
        cleaned = AlphabetCorrector.to_latin(name)
        
        # Убираем лишние символы
        cleaned = cleaned.lstrip('.-')
        
        # Первая буква заглавная
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:].upper()
        
        return cleaned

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


class BeamSearchDecoder:
    """Beam Search декодер для OCR"""
    
    def __init__(self, beam_width: int = 5, blank_idx: int = -1):
        self.beam_width = beam_width
        self.blank_idx = blank_idx
    
    def decode(self, probs: np.ndarray, labels: str) -> str:
        """
        Beam search декодирование
        
        Args:
            probs: матрица вероятностей [timesteps, num_classes]
            labels: строка с алфавитом
        
        Returns:
            декодированная строка
        """
        if probs is None or len(probs) == 0:
            return ""
        
        # Инициализация
        sequences = [([], 1.0)]  # (последовательность индексов, вероятность)
        
        for t in range(len(probs)):
            all_candidates = []
            
            for seq, score in sequences:
                # Получаем top-k вероятностей для текущего timestep
                top_k_idx = np.argsort(probs[t])[-self.beam_width * 2:]
                
                for idx in top_k_idx:
                    prob = probs[t][idx]
                    if prob < 0.01:  # Отсечение маловероятных
                        continue
                    
                    new_seq = seq + [idx]
                    new_score = score * prob
                    all_candidates.append((new_seq, new_score))
            
            # Оставляем top beam_width
            if all_candidates:
                ordered = sorted(all_candidates, key=lambda x: -x[1])
                sequences = ordered[:self.beam_width]
        
        if not sequences:
            return ""
        
        # Декодируем лучшую последовательность
        best_seq = sequences[0][0]
        
        # CTC декодирование: убираем повторы и blank
        decoded = []
        prev_idx = self.blank_idx
        for idx in best_seq:
            if idx != self.blank_idx and idx != prev_idx:
                if 0 <= idx < len(labels):
                    decoded.append(labels[idx])
            prev_idx = idx
        
        return ''.join(decoded)


class EnhancedOCRPostprocessor:
    """Комплексная постобработка OCR результатов"""
    
    def __init__(self):
        self.alphabet_corrector = AlphabetCorrector()
        self.format_validator = FormatValidator()
        self.beam_decoder = BeamSearchDecoder()
    
    def process_field(self, text: str, field_name: str, doc_type: str = 'INTPASSPORT') -> str:
        """Обработка поля с учётом его типа"""
        if not text:
            return text
        
        # Определяем тип поля и применяем соответствующую валидацию
        field_lower = field_name.lower()
        
        # Даты
        if 'date' in field_lower:
            return self.format_validator.validate_date(text)
        
        # Номер паспорта
        if 'licence_number' in field_lower:
            if doc_type == 'SNILS':
                return self.format_validator.validate_snils(text)
            elif doc_type == 'DL':
                return self.format_validator.validate_driver_license(text)
            else:
                return self.format_validator.validate_passport_number(text)
        
        # Код подразделения
        if 'organisation_code' in field_lower or 'department' in field_lower:
            return self.format_validator.validate_department_code(text)
        
        # Пол
        if 'sex' in field_lower:
            lang = 'rus' if '_ru' in field_lower else 'eng'
            return self.format_validator.validate_sex(text, lang)
        
        # Русские имена
        if '_ru' in field_lower and any(x in field_lower for x in ['name', 'last', 'first', 'middle']):
            return self.format_validator.validate_russian_name(text)
        
        # Английские имена
        if '_en' in field_lower and any(x in field_lower for x in ['name', 'last', 'first', 'middle']):
            return self.format_validator.validate_english_name(text)
        
        # Русский текст (место рождения, кем выдан и т.д.)
        if '_ru' in field_lower:
            return AlphabetCorrector.to_cyrillic(text)
        
        # Английский текст
        if '_en' in field_lower:
            return AlphabetCorrector.to_latin(text)
        
        return text
    
    def process_all_fields(self, ocr_results: Dict[str, str], doc_type: str = 'INTPASSPORT') -> Dict[str, str]:
        """Обработка всех полей документа"""
        processed = {}
        for field_name, text in ocr_results.items():
            processed[field_name] = self.process_field(text, field_name, doc_type)
        return processed
