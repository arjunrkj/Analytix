FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501 \
    BACKEND_URL=http://127.0.0.1:8000

WORKDIR /app

# Install backend + frontend dependencies
COPY backend/requirements.txt ./backend/requirements.txt
COPY frontend/requirements.txt ./frontend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r backend/requirements.txt -r frontend/requirements.txt

# Copy application code
COPY backend ./backend
COPY frontend ./frontend
COPY start.py ./start.py

EXPOSE 8501

CMD ["python", "start.py"]
