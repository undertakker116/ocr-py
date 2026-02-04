#!/usr/bin/env python3
"""
FastAPI сервер для Smart OCR (упрощённая версия).
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict
from collections import defaultdict

import os
import redis
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import time

from src.celery_app import celery_app

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".heic", ".heif"}
HEIC_EXTENSIONS = {".heic", ".heif"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
RESULT_TTL = 3600  # 1 час

# Rate limiting (простой in-memory лимитер)
RATE_LIMIT_ENABLED = True
RATE_LIMIT_REQUESTS = 20  # максимум запросов на IP
RATE_LIMIT_WINDOW = 60    # за 60 секунд (1 минута)

# Глобальная защита от перегрузки
MAX_QUEUE_SIZE = 50  # Максимум задач в очереди Celery
# Если в очереди больше 50 задач → отклоняем новые запросы
# При 2 воркерах и ~7 сек на задачу: 50 задач = ~3 минуты ожидания

# Redis конфигурация
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

# Redis клиент
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# Простой in-memory rate limiter (без Redis)
class SimpleRateLimiter:
    """Простой rate limiter в памяти приложения с автоочисткой"""
    def __init__(self):
        self.requests: Dict[str, list] = defaultdict(list)
        self.last_cleanup = time.time()
        self.cleanup_interval = 300  # Очистка каждые 5 минут
    
    def _cleanup_old_clients(self):
        """Удаляет IP которые давно не делали запросы"""
        now = time.time()
        
        # Очистка раз в 5 минут
        if now - self.last_cleanup < self.cleanup_interval:
            return
        
        # Удаляем IP у которых нет запросов за последние 5 минут
        inactive_threshold = now - (RATE_LIMIT_WINDOW * 5)
        clients_to_remove = []
        
        for client_id, timestamps in self.requests.items():
            if not timestamps or max(timestamps) < inactive_threshold:
                clients_to_remove.append(client_id)
        
        for client_id in clients_to_remove:
            del self.requests[client_id]
        
        self.last_cleanup = now
        
        if clients_to_remove:
            print(f"[RateLimiter] Очищено {len(clients_to_remove)} неактивных IP")
    
    def is_allowed(self, client_id: str) -> bool:
        """Проверяет, можно ли принять запрос от клиента"""
        if not RATE_LIMIT_ENABLED:
            return True
        
        now = time.time()
        
        # Периодическая очистка
        self._cleanup_old_clients()
        
        # Удаляем старые запросы этого клиента (старше окна)
        self.requests[client_id] = [
            req_time for req_time in self.requests[client_id]
            if now - req_time < RATE_LIMIT_WINDOW
        ]
        
        # Проверяем лимит
        if len(self.requests[client_id]) >= RATE_LIMIT_REQUESTS:
            return False
        
        # Добавляем текущий запрос
        self.requests[client_id].append(now)
        return True
    
    def get_remaining(self, client_id: str) -> int:
        """Возвращает оставшееся количество запросов"""
        now = time.time()
        recent = [
            req_time for req_time in self.requests[client_id]
            if now - req_time < RATE_LIMIT_WINDOW
        ]
        return max(0, RATE_LIMIT_REQUESTS - len(recent))

rate_limiter = SimpleRateLimiter()

# Проверяем поддержку HEIC
HEIC_SUPPORTED = False
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    pass


# ============================================================================
# МОДЕЛИ ДАННЫХ
# ============================================================================

class SubmitResponse(BaseModel):
    """Ответ на отправку задачи"""
    task_id: str = Field(..., description="Уникальный ID задачи")
    status: str = Field(..., description="Статус задачи (queued)")


# ============================================================================
# ПРИЛОЖЕНИЕ
# ============================================================================

app = FastAPI(
    title="OCR API @",
    description="API для распознавания российских документов",
    version="1.0.5",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================

def is_allowed_file(filename: str) -> bool:
    """Проверка допустимого расширения"""
    if not filename or not filename.strip():
        return False
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def convert_heic_to_jpeg_bytes(heic_bytes: bytes) -> bytes:
    """Конвертирует HEIC в JPEG bytes"""
    if not HEIC_SUPPORTED:
        raise HTTPException(status_code=400, detail="HEIC/HEIF не поддерживается")
    
    from PIL import Image
    import io
    
    img = Image.open(io.BytesIO(heic_bytes))
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    
    output = io.BytesIO()
    img.save(output, "JPEG", quality=95)
    return output.getvalue()


def check_redis() -> bool:
    """Проверка доступности Redis"""
    try:
        redis_client.ping()
        return True
    except Exception:
        return False


def get_queue_length() -> int:
    """Получить длину очереди Celery в Redis"""
    try:
        # Celery хранит задачи в списке 'celery'
        queue_length = redis_client.llen('celery')
        return queue_length
    except Exception:
        # Если не можем проверить - пропускаем (fail open)
        return 0


def check_celery() -> bool:
    """Проверка доступности Celery воркеров"""
    try:
        inspect = celery_app.control.inspect(timeout=2)
        stats = inspect.stats()
        return stats is not None and len(stats) > 0
    except Exception:
        return False


def get_task_result(task_id: str) -> dict:
    """Получить результат задачи из Redis"""
    try:
        data = redis_client.get(f"ocr:{task_id}")
    except redis.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Redis недоступен")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка Redis: {str(e)}")
    
    if data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Задача не найдена: {task_id}. Возможно, истёк TTL (1 час)."
        )
    
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Ошибка декодирования результата")


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/health", tags=["System"])
async def health_check():
    """Проверка состояния сервера"""
    redis_ok = check_redis()
    celery_ok = check_celery()
    queue_length = get_queue_length() if redis_ok else -1
    
    status = "healthy" if (redis_ok and celery_ok) else "degraded"
    
    # Если очередь переполнена - статус degraded
    if queue_length >= MAX_QUEUE_SIZE:
        status = "overloaded"
    
    return JSONResponse(content={
        "status": status,
        "redis": redis_ok,
        "celery": celery_ok,
        "queue_length": queue_length,
        "queue_limit": MAX_QUEUE_SIZE,
        "version": "2.3.0"
    })


@app.post("/ocr/submit", response_model=SubmitResponse, status_code=202, tags=["OCR"])
async def submit_document(
    request: Request,
    file: UploadFile = File(..., description="Изображение документа"),
    min_confidence: float = Query(default=70.0, ge=0, le=100),
    doc_type: str = Query(default="auto", description="Тип документа: auto, inn, passport, snils, dl")
):
    """
    Отправить изображение на распознавание.
    
    Возвращает task_id для отслеживания статуса через GET /ocr/result/{task_id}.
    
    **Защита от перегрузки:**
    - Per-IP лимит: 20 запросов в минуту
    - Глобальный лимит: максимум 50 задач в очереди
    
    Если очередь переполнена, вернётся ошибка 503 с рекомендацией подождать.
    """
    # 1. Проверка глобальной очереди (приоритет!)
    queue_length = get_queue_length()
    if queue_length >= MAX_QUEUE_SIZE:
        # Очередь переполнена - отклоняем всех
        wait_time_minutes = (queue_length * 7) // 60  # ~7 сек на задачу
        raise HTTPException(
            status_code=503,
            detail=f"Сервер перегружен. В очереди {queue_length} задач. Примерное время ожидания: {wait_time_minutes} мин. Попробуйте позже.",
            headers={
                "Retry-After": str(wait_time_minutes * 60),
                "X-Queue-Length": str(queue_length)
            }
        )
    
    # 2. Rate limiting по IP
    client_ip = request.client.host
    if not rate_limiter.is_allowed(client_ip):
        remaining = rate_limiter.get_remaining(client_ip)
        raise HTTPException(
            status_code=429,
            detail=f"Превышен лимит запросов для вашего IP. Максимум {RATE_LIMIT_REQUESTS} запросов в минуту. Попробуйте через минуту.",
            headers={
                "Retry-After": "60",
                "X-RateLimit-Limit": str(RATE_LIMIT_REQUESTS),
                "X-RateLimit-Remaining": str(remaining)
            }
        )
    
    # Проверка расширения
    if not is_allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Недопустимый формат. Разрешены: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Читаем файл
    content = await file.read()
    
    # Проверка размера
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Файл слишком большой. Максимум: {MAX_FILE_SIZE // 1024 // 1024} MB"
        )
    
    if len(content) < 1000:
        raise HTTPException(
            status_code=400,
            detail="Файл слишком маленький или повреждён"
        )
    
    # Конвертируем HEIC если нужно
    ext = Path(file.filename).suffix.lower()
    if ext in HEIC_EXTENSIONS:
        try:
            content = convert_heic_to_jpeg_bytes(content)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Ошибка конвертации HEIC: {str(e)}")
    
    # Генерируем task_id
    task_id = str(uuid.uuid4())
    
    # Создаём начальный статус в Redis
    initial_status = {
        "status": "queued",
        "task_id": task_id,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "doc_type": doc_type
    }
    
    try:
        redis_client.setex(
            f"ocr:{task_id}",
            RESULT_TTL,
            json.dumps(initial_status, ensure_ascii=False)
        )
    except redis.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Redis недоступен")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка сохранения в Redis: {str(e)}")
    
    # Отправляем задачу в Celery
    try:
        celery_app.send_task(
            "src.ocr_tasks.process_image_task",
            kwargs={
                "image_bytes_hex": content.hex(),
                "task_id": task_id,
                "min_confidence": min_confidence,
                "doc_type": doc_type
            }
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ошибка отправки задачи: {str(e)}")
    
    return SubmitResponse(task_id=task_id, status="queued")


@app.get("/ocr/result/{task_id}", tags=["OCR"])
async def get_result(task_id: str):
    """
    Получить результат распознавания по task_id.
    
    Статусы:
    - queued — задача в очереди
    - processing — обрабатывается
    - completed — готово, результат в поле result
    - failed — ошибка, описание в поле error
    """
    result = get_task_result(task_id)
    return JSONResponse(content=result)


@app.get("/ocr/history/{task_id}", tags=["OCR"])
async def get_history_by_id(task_id: str):
    """
    Получить результат из Redis по task_id.
    
    Алиас для /ocr/result/{task_id} - данные хранятся 1 час.
    """
    result = get_task_result(task_id)
    return JSONResponse(content=result)


# ============================================================================
# ЗАПУСК
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
