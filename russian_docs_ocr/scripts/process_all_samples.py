#!/usr/bin/env python3
"""
Скрипт для обработки всех изображений из папки samples.
Обрабатывает все изображения и сохраняет результаты в отдельную папку.
"""

import sys
from pathlib import Path
from russian_docs_ocr.document_processing import Pipeline
import json

def process_all_samples(samples_dir='../../samples', output_dir='../../results', 
                       model_format='ONNX', device='cpu', check_quality=False):
    """
    Обрабатывает все изображения из папки samples.
    
    Args:
        samples_dir: Путь к папке с образцами
        output_dir: Папка для сохранения результатов
        model_format: Формат модели
        device: Устройство для обработки
        check_quality: Проверять ли качество
    """
    samples_path = Path(samples_dir).resolve()
    output_path = Path(output_dir).resolve()
    
    if not samples_path.exists():
        print(f"Ошибка: папка {samples_path} не найдена")
        return
    
    # Создаем папку для результатов
    output_path.mkdir(exist_ok=True)
    
    print(f"Обработка изображений из: {samples_path}")
    print(f"Результаты будут сохранены в: {output_path}")
    print(f"Формат модели: {model_format}, Устройство: {device}")
    print("-" * 60)
    
    # Создаем pipeline один раз
    print("Инициализация Pipeline...")
    pipeline = Pipeline(model_format=model_format, device=device, verbose=False)
    
    # Находим все изображения
    image_extensions = {'.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(samples_path.rglob(f'*{ext}'))
    
    print(f"Найдено {len(image_files)} изображений\n")
    
    # Обрабатываем каждое изображение
    results_summary = []
    
    for i, img_path in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] Обработка: {img_path.name}")
        
        try:
            result = pipeline(
                img_path,
                check_quality=check_quality,
                low_quality=True,
                img_size=1500,
                ocr=True,
                get_doc_borders=True,
                find_text_fields=True
            )
            
            # Сохраняем результаты
            relative_path = img_path.relative_to(samples_path)
            result_dir = output_path / relative_path.parent
            result_dir.mkdir(parents=True, exist_ok=True)
            
            # Сохраняем JSON с результатами
            result_file = result_dir / f"{img_path.stem}_result.json"
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(result.full_report, f, ensure_ascii=False, indent=2)
            
            # Сохраняем информацию для сводки
            results_summary.append({
                'file': str(relative_path),
                'doctype': result.doctype,
                'has_ocr': result.ocr is not None,
                'ocr_fields': list(result.ocr.keys()) if result.ocr else [],
                'timing': result.timings.get('total', 0)
            })
            
            # Выводим краткую информацию
            if result.ocr:
                print(f"  ✓ Распознано {len(result.ocr)} полей")
                for field, text in list(result.ocr.items())[:3]:
                    print(f"    - {field}: {text[:50]}...")
            else:
                print(f"  ⚠ OCR результаты не найдены (DocType: {result.doctype})")
            
            print(f"  Время обработки: {result.timings.get('total', 0):.2f} сек")
            print()
            
        except Exception as e:
            print(f"  ✗ Ошибка при обработке: {e}")
            results_summary.append({
                'file': str(relative_path),
                'error': str(e)
            })
            print()
    
    # Сохраняем сводку
    summary_file = output_path / 'summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)
    
    print("-" * 60)
    print(f"Обработка завершена!")
    print(f"Результаты сохранены в: {output_path}")
    print(f"Сводка сохранена в: {summary_file}")
    
    # Статистика
    successful = sum(1 for r in results_summary if r.get('has_ocr', False))
    print(f"\nСтатистика:")
    print(f"  Всего обработано: {len(results_summary)}")
    print(f"  Успешно распознано: {successful}")
    print(f"  Не распознано: {len(results_summary) - successful}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Обработка всех изображений из папки samples'
    )
    parser.add_argument(
        '-s', '--samples_dir',
        help='Путь к папке с образцами',
        type=str,
        default='../../samples'
    )
    parser.add_argument(
        '-o', '--output_dir',
        help='Папка для сохранения результатов',
        type=str,
        default='../../results'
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
    
    args = parser.parse_args()
    
    process_all_samples(
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
        model_format=args.format,
        device=args.device,
        check_quality=args.check_quality
    )

