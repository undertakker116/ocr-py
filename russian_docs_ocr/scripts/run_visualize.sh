#!/bin/bash
# Обертка для запуска visualize_ocr.py с правильной версией Python

# Определяем путь к Python 3.11
PYTHON_CMD="python3.11"

# Проверяем наличие Python 3.11
if ! command -v $PYTHON_CMD &> /dev/null; then
    echo "Ошибка: Python 3.11 не найден!"
    echo "Установите Python 3.11 или используйте: python3 -m russian_docs_ocr.scripts.visualize_ocr"
    exit 1
fi

# Запускаем скрипт
cd "$(dirname "$0")"
$PYTHON_CMD visualize_ocr.py "$@"

