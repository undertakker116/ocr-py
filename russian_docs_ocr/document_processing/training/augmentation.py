"""
Аугментация данных для обучения OCR моделей.
Включает различные трансформации для улучшения робастности.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import random


class OCRAugmentation:
    """Аугментация изображений для обучения OCR"""
    
    def __init__(self,
                 brightness_range: Tuple[float, float] = (0.7, 1.3),
                 contrast_range: Tuple[float, float] = (0.7, 1.3),
                 noise_prob: float = 0.3,
                 blur_prob: float = 0.2,
                 perspective_prob: float = 0.3,
                 rotation_range: Tuple[float, float] = (-5, 5),
                 shadow_prob: float = 0.2):
        
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.noise_prob = noise_prob
        self.blur_prob = blur_prob
        self.perspective_prob = perspective_prob
        self.rotation_range = rotation_range
        self.shadow_prob = shadow_prob
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Применяет случайные аугментации"""
        aug_image = image.copy()
        
        # Яркость и контраст
        if random.random() < 0.5:
            aug_image = self._adjust_brightness_contrast(aug_image)
        
        # Шум
        if random.random() < self.noise_prob:
            aug_image = self._add_noise(aug_image)
        
        # Размытие
        if random.random() < self.blur_prob:
            aug_image = self._add_blur(aug_image)
        
        # Перспектива
        if random.random() < self.perspective_prob:
            aug_image = self._add_perspective(aug_image)
        
        # Поворот
        if random.random() < 0.3:
            aug_image = self._add_rotation(aug_image)
        
        # Тень
        if random.random() < self.shadow_prob:
            aug_image = self._add_shadow(aug_image)
        
        return aug_image

    def _adjust_brightness_contrast(self, image: np.ndarray) -> np.ndarray:
        """Изменение яркости и контраста"""
        brightness = random.uniform(*self.brightness_range)
        contrast = random.uniform(*self.contrast_range)
        
        image = image.astype(np.float32)
        image = image * contrast + (brightness - 1) * 127
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def _add_noise(self, image: np.ndarray) -> np.ndarray:
        """Добавление гауссовского шума"""
        noise_type = random.choice(['gaussian', 'salt_pepper', 'speckle'])
        
        if noise_type == 'gaussian':
            mean = 0
            sigma = random.uniform(5, 25)
            noise = np.random.normal(mean, sigma, image.shape)
            image = image.astype(np.float32) + noise
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        elif noise_type == 'salt_pepper':
            prob = random.uniform(0.01, 0.05)
            output = image.copy()
            # Salt
            salt = np.random.random(image.shape[:2]) < prob / 2
            output[salt] = 255
            # Pepper
            pepper = np.random.random(image.shape[:2]) < prob / 2
            output[pepper] = 0
            image = output
        
        elif noise_type == 'speckle':
            noise = np.random.randn(*image.shape) * 0.1
            image = image + image * noise
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def _add_blur(self, image: np.ndarray) -> np.ndarray:
        """Добавление размытия"""
        blur_type = random.choice(['gaussian', 'motion', 'median'])
        
        if blur_type == 'gaussian':
            ksize = random.choice([3, 5])
            image = cv2.GaussianBlur(image, (ksize, ksize), 0)
        
        elif blur_type == 'motion':
            ksize = random.choice([3, 5, 7])
            kernel = np.zeros((ksize, ksize))
            kernel[ksize // 2, :] = 1 / ksize
            image = cv2.filter2D(image, -1, kernel)
        
        elif blur_type == 'median':
            ksize = random.choice([3, 5])
            image = cv2.medianBlur(image, ksize)
        
        return image
    
    def _add_perspective(self, image: np.ndarray) -> np.ndarray:
        """Добавление перспективных искажений"""
        h, w = image.shape[:2]
        
        # Случайные смещения углов
        max_shift = min(h, w) * 0.05
        
        src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_pts = np.float32([
            [random.uniform(0, max_shift), random.uniform(0, max_shift)],
            [w - random.uniform(0, max_shift), random.uniform(0, max_shift)],
            [w - random.uniform(0, max_shift), h - random.uniform(0, max_shift)],
            [random.uniform(0, max_shift), h - random.uniform(0, max_shift)]
        ])
        
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        image = cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        return image

    def _add_rotation(self, image: np.ndarray) -> np.ndarray:
        """Добавление небольшого поворота"""
        angle = random.uniform(*self.rotation_range)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        return image
    
    def _add_shadow(self, image: np.ndarray) -> np.ndarray:
        """Добавление случайной тени"""
        h, w = image.shape[:2]
        
        # Создаём маску тени
        x1 = random.randint(0, w // 2)
        x2 = random.randint(w // 2, w)
        y1 = random.randint(0, h // 2)
        y2 = random.randint(h // 2, h)
        
        shadow_mask = np.zeros((h, w), dtype=np.float32)
        pts = np.array([[x1, 0], [x2, 0], [x2, h], [x1, h]], dtype=np.int32)
        cv2.fillPoly(shadow_mask, [pts], 1.0)
        
        # Размываем маску
        shadow_mask = cv2.GaussianBlur(shadow_mask, (21, 21), 0)
        
        # Применяем тень
        shadow_intensity = random.uniform(0.3, 0.7)
        
        if len(image.shape) == 3:
            shadow_mask = np.stack([shadow_mask] * 3, axis=-1)
        
        image = image.astype(np.float32)
        image = image * (1 - shadow_mask * (1 - shadow_intensity))
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image


class DocumentAugmentation:
    """Аугментация для полных изображений документов"""
    
    def __init__(self):
        self.ocr_aug = OCRAugmentation()
    
    def augment_document(self, image: np.ndarray, 
                         num_augmentations: int = 5) -> List[np.ndarray]:
        """Создаёт несколько аугментированных версий документа"""
        augmented = [image]  # Оригинал
        
        for _ in range(num_augmentations):
            aug_image = self.ocr_aug(image)
            augmented.append(aug_image)
        
        return augmented
    
    def augment_text_patch(self, patch: np.ndarray,
                           num_augmentations: int = 3) -> List[np.ndarray]:
        """Аугментация патча с текстом"""
        augmented = [patch]
        
        # Более мягкие аугментации для текстовых патчей
        mild_aug = OCRAugmentation(
            brightness_range=(0.8, 1.2),
            contrast_range=(0.8, 1.2),
            noise_prob=0.2,
            blur_prob=0.1,
            perspective_prob=0.1,
            rotation_range=(-2, 2),
            shadow_prob=0.1
        )
        
        for _ in range(num_augmentations):
            aug_patch = mild_aug(patch)
            augmented.append(aug_patch)
        
        return augmented


class SyntheticDataGenerator:
    """Генератор синтетических данных для OCR"""
    
    # Русский алфавит
    RU_ALPHABET = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    EN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    DIGITS = "0123456789"
    
    def __init__(self, font_paths: List[str] = None):
        self.font_paths = font_paths or []
        self.augmentation = OCRAugmentation()
    
    def generate_text_image(self, text: str, 
                            height: int = 31,
                            width: int = 200,
                            font_size: int = 20) -> np.ndarray:
        """
        Генерирует изображение с текстом
        
        Примечание: для полноценной работы требуется PIL/Pillow
        """
        try:
            from PIL import Image, ImageDraw, ImageFont
            
            # Создаём изображение
            img = Image.new('L', (width, height), color=255)
            draw = ImageDraw.Draw(img)
            
            # Пробуем загрузить шрифт
            try:
                if self.font_paths:
                    font = ImageFont.truetype(random.choice(self.font_paths), font_size)
                else:
                    font = ImageFont.load_default()
            except:
                font = ImageFont.load_default()
            
            # Рисуем текст
            draw.text((5, 5), text, fill=0, font=font)
            
            # Конвертируем в numpy
            image = np.array(img)
            
            # Применяем аугментацию
            if random.random() < 0.5:
                image = self.augmentation(image)
            
            return image
            
        except ImportError:
            # Fallback без PIL
            image = np.ones((height, width), dtype=np.uint8) * 255
            cv2.putText(image, text, (5, height - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
            return image
    
    def generate_random_name(self, lang: str = 'rus', length: int = None) -> str:
        """Генерирует случайное имя"""
        if length is None:
            length = random.randint(4, 12)
        
        alphabet = self.RU_ALPHABET if lang == 'rus' else self.EN_ALPHABET
        return ''.join(random.choices(alphabet, k=length))
    
    def generate_random_date(self) -> str:
        """Генерирует случайную дату"""
        day = random.randint(1, 28)
        month = random.randint(1, 12)
        year = random.randint(1950, 2020)
        return f"{day:02d}.{month:02d}.{year}"
    
    def generate_random_number(self, length: int = 10) -> str:
        """Генерирует случайный номер"""
        return ''.join(random.choices(self.DIGITS, k=length))
