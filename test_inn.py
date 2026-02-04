#!/usr/bin/env python3
"""
Тестовый скрипт для распознавания ИНН
"""

import sys
import json
from pathlib import Path

# Добавляем путь к модулям
sys.path.insert(0, str(Path(__file__).parent))

from russian_docs_ocr.document_processing.pipeline_modules.inn_recognizer import INNRecognizer


def main():
    """Основная функция"""
    if len(sys.argv) < 2:
        print("Использование: python test_inn.py <путь_к_изображению_инн>")
        print("Пример: python test_inn.py samples/inn.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Ошибка: файл не найден: {image_path}")
        sys.exit(1)
    
    print("="*60)
    print("ТЕСТ РАСПОЗНАВАНИЯ ИНН")
    print("="*60)
    print(f"Изображение: {image_path}\n")
    
    # Создаём распознаватель
    recognizer = INNRecognizer(
        use_paddle=True,
        use_easy=True,
        verbose=True
    )
    
    # Распознаём
    results = recognizer.recognize(image_path)
    
    # Выводим результаты
    recognizer.print_results(results)
    
    # Сохраняем в JSON
    output_file = Path(image_path).with_suffix('.inn_result.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nРезультаты сохранены в {output_file}")


if __name__ == "__main__":
    main()
