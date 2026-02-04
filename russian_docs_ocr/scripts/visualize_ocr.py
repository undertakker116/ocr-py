#!/usr/bin/env python3
"""
Скрипт для обработки изображений документов и визуализации результатов OCR.
Распознает текст на изображении и выводит его на фото.
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
from russian_docs_ocr.document_processing import Pipeline


def draw_text_on_image(img, text, bbox, font_scale=0.6, thickness=2):
    """
    Рисует текст на изображении в указанных координатах.
    
    Args:
        img: Изображение (numpy array)
        text: Текст для отображения
        bbox: Координаты bounding box [x1, y1, x2, y2]
        font_scale: Масштаб шрифта
        thickness: Толщина шрифта
    """
    if bbox is None or len(bbox) < 4:
        return img
    
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    
    # Рисуем прямоугольник вокруг текстового поля
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Подготавливаем текст для отображения
    if text:
        # Разбиваем длинный текст на строки
        words = text.split()
        lines = []
        current_line = ""
        
        for word in words:
            test_line = current_line + " " + word if current_line else word
            # Примерная ширина текста (приблизительно)
            text_width = len(test_line) * 10 * font_scale
            if text_width > (x2 - x1) and current_line:
                lines.append(current_line)
                current_line = word
            else:
                current_line = test_line
        
        if current_line:
            lines.append(current_line)
        
        # Рисуем текст
        y_offset = y1 - 10 if y1 > 20 else y2 + 20
        for i, line in enumerate(lines[:3]):  # Максимум 3 строки
            y_pos = y_offset + i * 25
            if y_pos < img.shape[0] - 10:
                # Фон для текста
                (text_width, text_height), baseline = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )
                cv2.rectangle(
                    img,
                    (x1, y_pos - text_height - 5),
                    (x1 + text_width + 5, y_pos + baseline),
                    (0, 0, 0),
                    -1
                )
                # Текст
                cv2.putText(
                    img,
                    line,
                    (x1, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (0, 255, 0),
                    thickness
                )
    
    return img


def visualize_ocr_results(img_path, output_path=None, model_format='ONNX', device='cpu', 
                          check_quality=False, img_size=1500):
    """
    Обрабатывает изображение и визуализирует результаты OCR.
    
    Args:
        img_path: Путь к входному изображению
        output_path: Путь для сохранения результата (если None, добавляется _result к имени файла)
        model_format: Формат модели ('ONNX', 'OpenVINO', 'CoreML')
        device: Устройство для обработки ('cpu' или 'gpu')
        check_quality: Проверять ли качество изображения
        img_size: Максимальный размер изображения
    """
    img_path = Path(img_path)
    if not img_path.exists():
        print(f"Ошибка: файл {img_path} не найден")
        return
    
    print(f"Обработка изображения: {img_path}")
    
    # Создаем pipeline
    print(f"Инициализация Pipeline (формат: {model_format}, устройство: {device})...")
    pipeline = Pipeline(model_format=model_format, device=device, verbose=True)
    
    # Обрабатываем изображение
    print("Запуск обработки...")
    result = pipeline(
        img_path,
        check_quality=check_quality,
        low_quality=True,  # Обрабатывать даже низкокачественные изображения
        img_size=img_size,
        ocr=True,
        get_doc_borders=True,
        find_text_fields=True
    )
    
    # Получаем обработанное изображение
    if result.img_with_fixed_perspective is not None:
        img = result.img_with_fixed_perspective.copy()
        print("Использовано изображение с исправленной перспективой")
    elif result.rotated_image is not None:
        img = result.rotated_image.copy()
        print("Использовано повернутое изображение")
    else:
        # Загружаем оригинальное изображение
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print("Использовано оригинальное изображение")
    
    # Получаем результаты OCR
    ocr_results = result.ocr
    text_fields_meta = result.text_fields_meta
    
    # Выводим информацию о типе документа
    doctype = result.doctype
    if doctype:
        print(f"Тип документа: {doctype}")
    else:
        print("Предупреждение: Тип документа не определен")
    
    if ocr_results is None:
        print("Предупреждение: OCR результаты не найдены")
        print("Возможные причины:")
        print("  - Тип документа не распознан")
        print("  - Документ не прошел проверку качества")
        print("  - Текстовые поля не найдены")
        
        # Все равно сохраняем изображение с информацией о качестве
        if result.quality:
            print(f"\nИнформация о качестве:")
            for key, value in result.quality.items():
                print(f"  {key}: {value}")
        
        # Сохраняем обработанное изображение даже без OCR
        if output_path is None:
            output_path = img_path.parent / f"{img_path.stem}_result{img_path.suffix}"
        else:
            output_path = Path(output_path)
        
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), img_bgr)
        print(f"\nОбработанное изображение сохранено: {output_path}")
        return
    
    print(f"\nРаспознанный текст:")
    print("-" * 50)
    for field_name, text in ocr_results.items():
        print(f"{field_name}: {text}")
    print("-" * 50)
    
    # Получаем координаты текстовых полей
    if text_fields_meta and 'bbox' in text_fields_meta:
        bboxes = text_fields_meta['bbox']
        field_names = text_fields_meta.get('labels', [])
        
        # Создаем словарь для быстрого поиска текста по координатам
        # Примечание: точное сопоставление координат может быть сложным,
        # поэтому мы просто выводим текст рядом с полями
        
        print(f"\nНайдено {len(bboxes)} текстовых полей")
        
        # Рисуем все bounding boxes
        for i, bbox in enumerate(bboxes):
            field_name = field_names[i] if i < len(field_names) else f"Field_{i}"
            text = ocr_results.get(field_name, "")
            
            if text:
                img = draw_text_on_image(img, f"{field_name}: {text}", bbox)
            else:
                # Просто рисуем прямоугольник, если текста нет
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(
                    img,
                    field_name,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1
                )
    else:
        # Если нет координат, просто выводим текст вверху изображения
        print("Координаты текстовых полей не найдены, выводим текст вверху изображения")
        y_offset = 30
        for field_name, text in ocr_results.items():
            display_text = f"{field_name}: {text}"
            cv2.putText(
                img,
                display_text[:50],  # Ограничиваем длину
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            y_offset += 30
    
    # Сохраняем результат
    if output_path is None:
        output_path = img_path.parent / f"{img_path.stem}_result{img_path.suffix}"
    else:
        output_path = Path(output_path)
    
    # Конвертируем обратно в BGR для сохранения
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), img_bgr)
    
    print(f"\nРезультат сохранен: {output_path}")
    print(f"Тип документа: {result.doctype}")
    print(f"Время обработки: {result.timings.get('total', 0):.2f} сек")


def main():
    parser = argparse.ArgumentParser(
        description='Обработка изображений документов с визуализацией результатов OCR'
    )
    parser.add_argument(
        '-i', '--img_path',
        help='Путь к изображению',
        type=Path,
        required=True
    )
    parser.add_argument(
        '-o', '--output',
        help='Путь для сохранения результата (по умолчанию: имя_файла_result.jpg)',
        type=Path,
        default=None
    )
    parser.add_argument(
        '-f', '--format',
        help='Формат модели (ONNX, OpenVINO, CoreML)',
        type=str,
        default='ONNX',
        choices=['ONNX', 'OpenVINO', 'CoreML']
    )
    parser.add_argument(
        '-d', '--device',
        help='Устройство для обработки (cpu или gpu)',
        type=str,
        default='cpu',
        choices=['cpu', 'gpu']
    )
    parser.add_argument(
        '--check_quality',
        help='Проверять качество изображения',
        action='store_true'
    )
    parser.add_argument(
        '--img_size',
        help='Максимальный размер изображения',
        type=int,
        default=1500
    )
    
    args = parser.parse_args()
    
    visualize_ocr_results(
        img_path=args.img_path,
        output_path=args.output,
        model_format=args.format,
        device=args.device,
        check_quality=args.check_quality,
        img_size=args.img_size
    )


if __name__ == '__main__':
    main()

