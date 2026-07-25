FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ml ./ml
COPY service ./service
COPY scripts ./scripts
COPY config.yaml .

ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db
EXPOSE 8000
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
