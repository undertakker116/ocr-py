# Производительность и масштабирование Smart OCR API

## Текущая конфигурация

### Ресурсы

**API сервер:**
- Workers: 2 (uvicorn)
- Memory: 2GB
- CPU: не ограничено
- Контейнер: легковесный (только FastAPI + Redis клиент)

**Worker (OCR обработка):**
- Concurrency: 2 процесса (prefork)
- Memory: 8GB
- CPU: 6 ядер
- Max tasks per child: 10 (перезапуск после 10 задач для очистки памяти)
- Модели кэшируются в volumes

**Redis:**
- Memory: 512MB
- Policy: volatile-ttl (удаляет старые результаты)
- Persistence: AOF + RDB snapshots
- TTL результатов: 1 час

## Производительность

### Время обработки

**Первый запрос (холодный старт):**
- ~30-40 секунд (загрузка ML моделей в память)
- Модели: PaddleOCR, EasyOCR, внутренние ONNX модели

**Последующие запросы (горячий кэш):**
- Паспорт РФ: ~5-8 секунд
- Загранпаспорт: ~6-9 секунд
- Водительское удостоверение: ~7-10 секунд
- СНИЛС: ~4-6 секунд
- ИНН: ~5-7 секунд

### Пропускная способность

**Текущая конфигурация (2 воркера):**
- Одновременно: ~2 документа
- В очереди: неограниченно (Redis)
- Пропускная способность: ~15-20 документов/минуту (после прогрева)
- За час: ~900-1200 документов

**Узкое место:** Worker concurrency (2 процесса)

## Масштабирование

### Вертикальное (увеличение ресурсов)

**Увеличить concurrency воркера:**

```yaml
# docker-compose.yml
worker:
  command: >
    celery -A src.ocr_tasks worker
    --loglevel=INFO
    --concurrency=4  # было 2
    --pool=prefork
    --max-tasks-per-child=10
  deploy:
    resources:
      limits:
        cpus: '8'      # было 6
        memory: 12G    # было 8G
```

**Результат:**
- Одновременно: ~4 документа
- Пропускная способность: ~30-40 документов/минуту
- За час: ~1800-2400 документов

### Горизонтальное (добавление воркеров)

**Добавить второй воркер:**

```yaml
# docker-compose.yml
worker:
  # ... существующий воркер

worker-2:
  build:
    context: .
    dockerfile: Dockerfile.worker
  container_name: smart-ocr-worker-2
  environment:
    - REDIS_HOST=redis
    - REDIS_PORT=6379
    - PYTHONUNBUFFERED=1
  depends_on:
    redis:
      condition: service_healthy
  command: >
    celery -A src.ocr_tasks worker
    --loglevel=INFO
    --concurrency=2
    --pool=prefork
    --max-tasks-per-child=10
  volumes:
    - ocr-models-paddlex:/root/.paddlex
    - ocr-models-easyocr:/root/.EasyOCR
  restart: unless-stopped
  deploy:
    resources:
      limits:
        cpus: '6'
        memory: 8G
```

**Результат:**
- Воркеров: 2 × 2 concurrency = 4 процесса
- Одновременно: ~4 документа
- Пропускная способность: ~30-40 документов/минуту
- За час: ~1800-2400 документов

### Масштабирование API

**Увеличить количество uvicorn воркеров:**

```yaml
api:
  command: uvicorn src.api_server:app --host 0.0.0.0 --port 8000 --workers 4  # было 2
  deploy:
    resources:
      limits:
        memory: 3G  # было 2G
```

**Когда нужно:**
- Много одновременных запросов на /submit
- Много запросов на /result (проверка статуса)
- API становится узким местом

## Ограничения

### Текущие ограничения

**Размер файла:**
- Максимум: 20 MB
- Минимум: 1 KB

**Форматы:**
- JPG, JPEG, PNG, BMP, TIFF, WebP, HEIC

**TTL результатов:**
- 1 час в Redis
- После этого результат удаляется

**Нет rate limiting:**
- ❌ Один клиент может забить всю очередь
- ❌ Нет защиты от DDoS
- ❌ Нет приоритизации запросов

## Рекомендации по масштабированию

### Малая нагрузка (<100 документов/час)
```yaml
API: 2 workers, 2GB RAM
Worker: 2 concurrency, 6 CPU, 8GB RAM
Redis: 512MB
```
**Стоимость:** ~$50-100/месяц (VPS)

### Средняя нагрузка (100-500 документов/час)
```yaml
API: 4 workers, 3GB RAM
Worker: 4 concurrency, 8 CPU, 12GB RAM
Redis: 1GB
```
**Стоимость:** ~$150-250/месяц (VPS)

### Высокая нагрузка (500-2000 документов/час)
```yaml
API: 4 workers, 4GB RAM
Worker-1: 4 concurrency, 8 CPU, 12GB RAM
Worker-2: 4 concurrency, 8 CPU, 12GB RAM
Redis: 2GB
```
**Стоимость:** ~$300-500/месяц (2 VPS или dedicated)

### Очень высокая нагрузка (>2000 документов/час)
- Kubernetes кластер
- Автоскейлинг воркеров
- Load balancer для API
- Redis Cluster
- Мониторинг (Prometheus + Grafana)

## Мониторинг

### Метрики для отслеживания

**API:**
- Requests per second (RPS)
- Response time (p50, p95, p99)
- Error rate
- Active connections

**Worker:**
- Queue length (Redis LLEN celery)
- Tasks processed per minute
- Task duration (avg, max)
- Memory usage per worker
- CPU usage

**Redis:**
- Memory usage
- Connected clients
- Commands per second
- Evicted keys (если память заполнена)

### Команды для мониторинга

```bash
# Длина очереди
docker exec smart-ocr-redis redis-cli LLEN celery

# Статистика воркеров
docker exec smart-ocr-worker celery -A src.ocr_tasks inspect stats

# Активные задачи
docker exec smart-ocr-worker celery -A src.ocr_tasks inspect active

# Память Redis
docker exec smart-ocr-redis redis-cli INFO memory

# Логи в реальном времени
docker compose logs -f worker
```

## Оптимизация

### 1. Кэширование моделей
✅ Уже реализовано через Docker volumes

### 2. Batch processing
❌ Не реализовано
- Обрабатывать несколько документов одновременно
- Снизить overhead на загрузку моделей

### 3. GPU ускорение
❌ Не реализовано
- PaddleOCR поддерживает GPU
- Ускорение в 3-5 раз
- Требует NVIDIA GPU + CUDA

### 4. Приоритизация задач
❌ Не реализовано
- VIP клиенты обрабатываются первыми
- Разные очереди для разных типов документов

### 5. Кэширование результатов
❌ Не реализовано
- Кэшировать результаты по хэшу изображения
- Избежать повторной обработки одинаковых документов

## Проблемы и решения

### Проблема: Очередь растёт
**Причина:** Worker не успевает обрабатывать
**Решение:**
1. Увеличить concurrency
2. Добавить воркеров
3. Оптимизировать код OCR

### Проблема: Высокое потребление памяти
**Причина:** Утечки памяти в ML моделях
**Решение:**
1. `--max-tasks-per-child=10` (уже настроено)
2. Мониторить память
3. Перезапускать воркеры по расписанию

### Проблема: Медленная первая обработка
**Причина:** Загрузка моделей
**Решение:**
1. Прогревать воркеры при старте
2. Использовать readiness probe
3. Кэшировать модели в RAM disk

### Проблема: Redis заполняется
**Причина:** Много результатов, TTL не успевает
**Решение:**
1. Увеличить память Redis
2. Уменьшить TTL результатов
3. Использовать `volatile-ttl` policy (уже настроено)

## Безопасность

### Текущие уязвимости

❌ **Нет rate limiting**
- Один пользователь может забить API

❌ **Нет аутентификации**
- Любой может использовать API

❌ **Нет квот**
- Нет ограничений на количество запросов

❌ **Нет валидации контента**
- Можно загрузить вредоносный файл

### Рекомендации

1. Добавить rate limiting (см. следующий раздел)
2. Добавить API ключи
3. Добавить квоты на пользователя
4. Валидировать содержимое файлов
5. Добавить CORS правила
6. Использовать HTTPS
7. Логировать все запросы

## Стоимость инфраструктуры

### AWS (примерные цены)

**Малая нагрузка:**
- EC2 t3.xlarge (4 vCPU, 16GB): ~$120/месяц
- ElastiCache Redis: ~$30/месяц
- **Итого:** ~$150/месяц

**Средняя нагрузка:**
- EC2 c5.2xlarge (8 vCPU, 16GB): ~$250/месяц
- ElastiCache Redis: ~$50/месяц
- **Итого:** ~$300/месяц

**Высокая нагрузка:**
- 2× EC2 c5.2xlarge: ~$500/месяц
- ElastiCache Redis: ~$100/месяц
- Load Balancer: ~$20/месяц
- **Итого:** ~$620/месяц

### VPS (Hetzner, DigitalOcean)

**Малая нагрузка:**
- VPS 8GB RAM, 4 CPU: ~$40-60/месяц

**Средняя нагрузка:**
- VPS 16GB RAM, 8 CPU: ~$80-120/месяц

**Высокая нагрузка:**
- 2× VPS 16GB RAM, 8 CPU: ~$160-240/месяц

## Выводы

**Текущая конфигурация подходит для:**
- Малого и среднего бизнеса
- До 1000 документов в час
- Бюджет ~$100-200/месяц

**Для масштабирования нужно:**
1. Добавить rate limiting ✅ (добавим сейчас)
2. Увеличить concurrency воркеров
3. Добавить мониторинг
4. Настроить автоскейлинг
5. Добавить аутентификацию
