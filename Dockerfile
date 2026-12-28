FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-api.txt requirements-api.txt
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements-api.txt
COPY . .
EXPOSE 8000 8501
