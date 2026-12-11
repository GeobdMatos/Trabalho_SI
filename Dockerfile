FROM python:3.11-slim

WORKDIR /app

# Dependências do sistema para OCR e OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-por \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Dependências Python
COPY requirements.txt .

RUN pip install --no-cache-dir \
    numpy==2.2.6 \
    pandas==2.2.3 \
    scikit-learn==1.6.1 \
    opencv-python-headless==4.11.0.86 \
    tensorflow-cpu==2.22.0 \
    fastapi uvicorn requests pydantic pillow joblib pytesseract python-multipart

# Código da aplicação
COPY src/ ./src/

# Modelos treinados
COPY modelos/ ./modelos/

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.api.servidor_api:app", "--host", "0.0.0.0", "--port", "8000"]
