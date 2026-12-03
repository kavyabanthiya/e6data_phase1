FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api ./api
COPY agent ./agent
COPY database ./database
COPY data ./data
COPY evaluation ./evaluation
COPY tools ./tools
COPY tests ./tests
RUN mkdir -p /app/logs /app/reports

EXPOSE 8000
