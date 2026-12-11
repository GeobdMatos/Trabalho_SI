import base64
import os
import cv2
import joblib
import numpy as np
import pandas as pd
import pytesseract
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from src.api.main import PALAVRAS, ROTULOS, ler_mrz, ocr, orientar, preparar

if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
else:
    pytesseract.pytesseract.tesseract_cmd = "tesseract"

BASE_DIR = Path(__file__).resolve().parents[2]
CAMINHO_MODELO = BASE_DIR / "modelos" / "modelo_passaporte.joblib"
artefato = joblib.load(CAMINHO_MODELO)
modelo = artefato["modelo"]
colunas_esperadas = artefato["colunas"]

app = FastAPI()

class Entrada(BaseModel):
    url: str | None = None
    base64: str | None = None

def extrair_features_imagem(img: np.ndarray) -> dict:
    img = orientar(img)
    texto = ocr(preparar(img, 2000))

    features = {}
    for p in PALAVRAS:
        features[p] = int(p in texto)
    features["rotulos_passaporte"] = sum(t in texto for t in ROTULOS)

    mrz, pais = ler_mrz(img)
    features["mrz"] = mrz
    features["paisBrasil"] = int(pais == "BRA")
    features["mrzEstrangeiro"] = int(mrz == 1 and len(pais) == 3 and pais != "BRA")
    return features

@app.get("/")
def inicio():
    return {"status": "servidor funcionando"}

@app.post("/predict")
def predict(entrada: Entrada):
    if entrada.url:
        try:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            resp = requests.get(entrada.url, headers=headers, timeout=15)
            resp.raise_for_status()
            img_bytes = resp.content
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Erro ao baixar imagem: {e}")
    elif entrada.base64:
        try:
            b64_limpo = entrada.base64.split(",")[-1]
            img_bytes = base64.b64decode(b64_limpo)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Base64 inválido: {e}")
    else:
        raise HTTPException(status_code=400, detail="Envie 'url' ou 'base64' no JSON.")

    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Não foi possível decodificar a imagem.")

    features = extrair_features_imagem(img)
    df_entrada = pd.DataFrame([features])[colunas_esperadas]

    classe_prevista = modelo.predict(df_entrada)[0]
    probabilidades = modelo.predict_proba(df_entrada)[0]
    confianca = float(np.max(probabilidades))

    return {
        "doc": str(classe_prevista),
        "confidence": round(confianca, 4)
    }   