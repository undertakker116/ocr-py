"""
Celery конфигурация для Smart OCR (упрощённая версия).
"""

import os
from celery import Celery

# Redis конфигурация
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"

# Celery приложение
celery_app = Celery(
    "smart_ocr",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["src.ocr_tasks"]
)

# Конфигурация
celery_app.conf.update(
    # Сериализация
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    
    # Таймауты
    task_time_limit=600,        # 10 минут максимум
    task_soft_time_limit=540,   # 9 минут soft limit
    
    # Надёжность
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    
    # Prefetch
    worker_prefetch_multiplier=1,  # По 1 задаче за раз
    
    # Результаты
    result_expires=3600,  # TTL 1 час
    
    # Логирование
    worker_hijack_root_logger=False,
)
