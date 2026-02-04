"""
Celery задачи для Smart OCR (упрощённая версия).
"""

import json
import tempfile
import os
import time
import gc
from datetime import datetime
from typing import Dict, Optional

import redis
import numpy as np

from src.celery_app import celery_app

# Redis конфигурация
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

RESULT_TTL = 3600

# Глобальный экземпляр OCR
_ocr_instance = None


def get_ocr():
    """Ленивая инициализация SmartOCR"""
    global _ocr_instance
    if _ocr_instance is None:
        from src.smart_ocr import SmartOCR
        print("[Worker] Инициализация SmartOCR...")
        _ocr_instance = SmartOCR(
            verbose=False,
            use_preprocessing=True,
            use_postprocessing=True,
            use_ensemble=True
        )
    return _ocr_instance


def convert_to_serializable(obj):
    """Конвертирует numpy типы в стандартные Python типы"""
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


def get_russian_doc_type(doc_type: str) -> str:
    """Конвертирует тип документа в русское название"""
    doc_names = {
        "INTPASSPORT": "Внутренний паспорт РФ",
        "EXTPASSPORT": "Загранпаспорт РФ",
        "DL": "Водительское удостоверение",
        "SNILS": "СНИЛС",
        "INN": "ИНН"
    }
    return doc_names.get(doc_type, doc_type)


def convert_fields_to_russian(fields: Dict, doc_type: str) -> Dict:
    """Конвертирует названия полей в русские"""
    if not fields:
        return {}

    if doc_type == "INTPASSPORT":
        mapping = {
            "series": "серия",
            "number": "номер",
            "surname": "фамилия",
            "name": "имя",
            "patronymic": "отчество",
            "birth_date": "дата_рождения",
            "birth_place": "место_рождения",
            "sex": "пол",
            "issue_date": "дата_выдачи",
            "department_code": "код_подразделения",
            "issued_by": "кем_выдан"
        }
    elif doc_type == "DL":
        mapping = {
            "license_number": "номер_ву",
            "last_name_ru": "фамилия",
            "first_name_ru": "имя",
            "middle_name_ru": "отчество",
            "birth_date": "дата_рождения",
            "issue_date": "дата_выдачи",
            "expiration_date": "срок_действия"
        }
    elif doc_type == "SNILS":
        mapping = {
            "snils_number": "номер_снилс",
            "surname": "фамилия",
            "name": "имя",
            "patronymic": "отчество",
            "birth_date": "дата_рождения",
            "sex": "пол"
        }
    elif doc_type == "INN":
        mapping = {
            "inn_number": "номер_инн",
            "surname": "фамилия",
            "name": "имя",
            "patronymic": "отчество",
            "birth_date": "дата_рождения",
            "birth_place": "место_рождения",
            "sex": "пол"
        }
    else:
        mapping = {}

    result = {}
    for eng_key, value in fields.items():
        rus_key = mapping.get(eng_key, eng_key)
        result[rus_key] = value

    return result


def update_task_status(task_id: str, status: str, result: Optional[Dict] = None, 
                       error: Optional[str] = None):
    """Обновляет статус задачи в Redis"""
    data = {
        "status": status,
        "task_id": task_id,
        "updated_at": datetime.utcnow().isoformat() + "Z"
    }
    
    if result is not None:
        data["result"] = result
    
    if error is not None:
        data["error"] = error
    
    # Сохраняем в Redis (TTL 1 час)
    redis_client.setex(
        f"ocr:{task_id}",
        RESULT_TTL,
        json.dumps(data, ensure_ascii=False)
    )


@celery_app.task(bind=True)
def process_image_task(self, image_bytes_hex: str, task_id: str, 
                       min_confidence: float = 70.0, doc_type: str = "auto"):
    """
    Celery задача для обработки изображения.
    
    Args:
        image_bytes_hex: изображение в hex формате
        task_id: ID задачи
        min_confidence: минимальная уверенность
        doc_type: тип документа (auto, inn, passport, snils, dl)
    """
    temp_path = None
    start_time = time.time()
    
    try:
        print(f"[Worker] Начало обработки {task_id} (тип: {doc_type})")
        
        # Обновляем статус
        update_task_status(task_id, "processing")
        
        # Декодируем изображение
        image_bytes = bytes.fromhex(image_bytes_hex)
        del image_bytes_hex
        gc.collect()
        
        # Создаём временный файл
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(image_bytes)
            temp_path = f.name
        
        del image_bytes
        gc.collect()
        
        # Обрабатываем
        ocr = get_ocr()
        ocr.set_min_confidence(min_confidence)
        
        # Если указан тип ИНН, используем специальный метод
        if doc_type.lower() == "inn":
            raw_result = ocr.process_inn(temp_path)
        else:
            raw_result = ocr.process(temp_path, skip_quality_check=False)
        
        # Формируем результат
        detected_doc_type = raw_result.get("document_type", "")
        fields = raw_result.get("fields", {})
        
        safe_result = {
            "accepted": raw_result.get("accepted", True),
            "confidence": round(float(raw_result.get("confidence", 0)), 1),
            "document_type": get_russian_doc_type(detected_doc_type),
            "fields": convert_fields_to_russian(fields, detected_doc_type) if raw_result.get("accepted") else None,
            "recommendation": raw_result.get("recommendation")
        }
        
        safe_result = convert_to_serializable(safe_result)
        
        processing_time = time.time() - start_time
        print(f"[Worker] Завершено {task_id} за {processing_time:.2f}с")
        
        # Сохраняем результат
        update_task_status(task_id, "completed", result=safe_result)
        
        gc.collect()
        return {"status": "completed", "task_id": task_id}
        
    except Exception as e:
        processing_time = time.time() - start_time
        error_msg = str(e)[:200]
        print(f"[Worker] Ошибка {task_id}: {error_msg}")
        update_task_status(task_id, "failed", error=error_msg)
        return {"status": "failed", "task_id": task_id, "error": error_msg}
        
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass
        gc.collect()
