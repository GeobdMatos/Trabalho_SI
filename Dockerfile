FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-por \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir \
    numpy==2.2.6 \
    pandas==2.2.3 \
    scikit-learn==1.6.1 \
    opencv-python-headless==4.11.0.86 \
    fastapi uvicorn requests pydantic pillow joblib pytesseract

COPY main.py servidor_simples.py modelo_passaporte.joblib ./

EXPOSE 8000

CMD ["uvicorn", "servidor_simples:app", "--host", "0.0.0.0", "--port", "8000"]
