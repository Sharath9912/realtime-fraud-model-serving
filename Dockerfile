# Serving image for the fraud model API.
# Build:  docker build -t fraud-serving .
# Run:    docker run -p 8000:8000 fraud-serving
# Or:     docker compose up --build
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached unless
# requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code and the trained model artifact. The API loads
# artifacts/model.joblib at first /score call, so it must ship
# in the image.
COPY src/ ./src/
COPY artifacts/ ./artifacts/

ENV PYTHONPATH=/app/src

# Run as an unprivileged user, not root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "fraud_serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
