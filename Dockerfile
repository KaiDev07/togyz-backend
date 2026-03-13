FROM python:3.10-slim

# Системные зависимости
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Устанавливаем легкую CPU-версию PyTorch
RUN pip install --no-cache-dir torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu

# 2. Устанавливаем FastAPI и остальные библиотеки
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем сервер и веса модели
COPY . .

# Открываем порт 5000
EXPOSE 5000

# Запускаем сервер через Uvicorn
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "5000", "--workers", "1"]