# Smart OCR API — Production Ready

Асинхронный API для распознавания российских документов (паспорта, водительские удостоверения, СНИЛС) с использованием PaddleOCR и EasyOCR.

### Запуск

```bash
# Клонировать проект
git clone <your-repo>
cd deploy

# Запустить все сервисы
docker compose up -d --build

# Проверить статус
docker compose ps

# Проверить логи
docker compose logs -f
```

### Проверка работоспособности

```bash
# Health check
curl http://localhost:8000/health

# Swagger документация
open http://localhost:8000/docs
```



**3 Docker контейнера:**

1. **Redis** — брокер очередей + хранилище результатов (TTL 1 час)
2. **API** — FastAPI сервер (2 воркера uvicorn)
3. **Worker** — Celery воркер для OCR (2 процесса)

### Порты

- `8000` — API (FastAPI)
- `6380` — Redis (внешний доступ)

##  API Endpoints

### POST /ocr/submit
Отправить изображение на распознавание

**Request:**
```bash
curl -X POST "http://localhost:8000/ocr/submit" \
  -F "file=@document.jpg" \
  -F "min_confidence=70"
```

**Response:**
```json
{
  "task_id": "abc-123-def-456",
  "status": "queued"
}
```

### GET /ocr/result/{task_id}
Получить результат распознавания

**Request:**
```bash
curl "http://localhost:8000/ocr/result/abc-123-def-456"
```

**Response (queued):**
```json
{
  "status": "queued",
  "task_id": "abc-123-def-456",
  "created_at": "2025-12-15T10:00:00Z"
}
```

**Response (completed):**
```json
{
  "status": "completed",
  "task_id": "abc-123-def-456",
  "updated_at": "2025-12-15T10:00:30Z",
  "result": {
    "accepted": true,
    "confidence": 85.5,
    "document_type": "Внутренний паспорт РФ",
    "fields": {
      "фамилия": "ИВАНОВ",
      "имя": "ИВАН",
      "отчество": "ИВАНОВИЧ",
      "серия": "45 18",
      "номер": "123456",
      "дата_рождения": "01.01.1990",
      "место_рождения": "ГОР. МОСКВА",
      "пол": "МУЖ.",
      "дата_выдачи": "15.12.2010",
      "код_подразделения": "770-001",
      "кем_выдан": "ОТДЕЛОМ УФМС РОССИИ..."
    }
  }
}
```

**Response (failed):**
```json
{
  "status": "failed",
  "task_id": "abc-123-def-456",
  "error": "Не удалось распознать документ"
}
```

### GET /ocr/history/{task_id}
Алиас для `/ocr/result/{task_id}` — получить результат из Redis

### GET /health
Проверка работоспособности всех сервисов

**Response:**
```json
{
  "status": "healthy",
  "redis": true,
  "celery": true,
  "version": "2.3.0"
}
```

## Поддерживаемые документы

- ✅ Внутренний паспорт РФ (1997, 2011)
- ✅ Загранпаспорт РФ (2003, 2007)
- ✅ Водительское удостоверение (2011, 2020)
- ✅ СНИЛС (1996)
- ✅ ИНН (Идентификационный номер налогоплательщика)

## 📸 Поддерживаемые форматы

- JPG, JPEG
- PNG
- BMP
- TIFF, TIF
- WebP
- HEIC, HEIF (iPhone фото)

**Ограничения:**
- Максимальный размер: 20 MB
- Минимальный размер: 1 KB

## Конфигурация

### Переменные окружения

Настраиваются в `docker-compose.yml`:

```yaml
environment:
  - REDIS_HOST=redis
  - REDIS_PORT=6379
  - PYTHONUNBUFFERED=1
  - PADDLEOCR_LOG_LEVEL=ERROR
```

### Ресурсы

**API:**
- Memory: 2GB
- Workers: 2

**Worker:**
- CPU: 2 cores
- Memory: 4GB
- Concurrency: 2 процесса

**Redis:**
- Memory: 512MB
- TTL результатов: 1 час

## Управление

### Просмотр логов

```bash
# Все сервисы
docker compose logs -f

# Конкретный сервис
docker compose logs -f api
docker compose logs -f worker
docker compose logs -f redis
```

### Перезапуск

```bash
# Все сервисы
docker compose restart

# Конкретный сервис
docker compose restart api
docker compose restart worker
```

### Остановка

```bash
docker compose down

# С удалением volumes (очистка данных)
docker compose down -v
```

### Обновление кода

```bash
# Пересобрать образы
docker compose down
docker compose up -d --build
```

## Мониторинг

### Проверка очереди Redis

```bash
docker exec smart-ocr-redis redis-cli LLEN celery
```

### Проверка памяти Redis

```bash
docker exec smart-ocr-redis redis-cli INFO memory
```

### Статистика Celery

```bash
docker exec smart-ocr-worker celery -A src.ocr_tasks inspect stats
```

## Troubleshooting

### API не отвечает

```bash
# Проверить статус
docker compose ps

# Проверить логи
docker compose logs api

# Перезапустить
docker compose restart api
```

### Worker не обрабатывает задачи

```bash
# Проверить логи
docker compose logs worker

# Проверить подключение к Redis
docker exec smart-ocr-worker redis-cli -h redis ping

# Перезапустить
docker compose restart worker
```

### Redis недоступен

```bash
# Проверить статус
docker compose ps redis

# Проверить логи
docker compose logs redis

# Перезапустить
docker compose restart redis
```

### Медленная обработка

**Первый запрос:** ~30 секунд (загрузка ML моделей)
**Последующие:** ~5-10 секунд

Модели кэшируются в Docker volumes:
- `ocr-models-paddlex`
- `ocr-models-easyocr`

##  Production деплой

### 1. Подготовка сервера

```bash
# Установка Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER

# Перелогиниться
newgrp docker
```

### 2. Загрузка проекта

```bash
# Через Git
git clone <your-repo> /opt/smart-ocr
cd /opt/smart-ocr/deploy

# Или через scp
scp -r deploy/* user@server:/opt/smart-ocr/
```

### 3. Запуск

```bash
cd /opt/smart-ocr
docker compose up -d --build
```

### 4. Настройка Nginx (опционально)

```nginx
server {
    listen 80;
    server_name your-domain.com;
    
    client_max_body_size 50M;
    proxy_read_timeout 300;
    
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### 5. SSL (Let's Encrypt)

```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.com
```

## Структура проекта

```
deploy/
├── docker-compose.yml       # Оркестрация контейнеров
├── Dockerfile               # API образ (легковесный)
├── Dockerfile.worker        # Worker образ (с ML)
├── requirements-api.txt     # Зависимости API
├── requirements.txt         # Зависимости Worker
├── .dockerignore           # Исключения для Docker
├── README.md               # Эта документация
├── src/
│   ├── __init__.py
│   ├── api_server.py       # FastAPI сервер
│   ├── celery_app.py       # Конфигурация Celery
│   ├── ocr_tasks.py        # Celery задачи
│   └── smart_ocr.py        # ML модуль
└── russian_docs_ocr/       # Модели и конфигурация
```



## Производительность

**Пропускная способность:**
- ~15 документов одновременно
- ~5-10 секунд на документ (после прогрева)
- ~120-180 документов в час (2 воркера)

**Оптимизация:**
- Увеличьте `concurrency` в docker-compose.yml
- Добавьте больше worker контейнеров
- Увеличьте ресурсы (CPU/Memory)

## Лицензия

MIT License

---

**Разработано @emil4ik для распознавания российских документов**
