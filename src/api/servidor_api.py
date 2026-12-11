
import os
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import pytesseract

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.api.main import (
    PALAVRAS,
    ROTULOS,
    ler_mrz,
    ocr,
    orientar,
    preparar,
    sem_acento,
)


# =========================================================
# CONFIGURAÇÕES
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

CAMINHO_MODELO_TEXTO = (
    BASE_DIR / "modelos" / "modelo_passaporte.joblib"
)

CAMINHO_MODELO_IMAGEM = (
    BASE_DIR / "modelos" / "EfficientNetB0_transfer.keras"
)

CLASSES_IMAGEM = [
    "passaporte_br",
    "estrangeiro",
    "nao_passaporte",
]

LIMITE_IMAGEM_BYTES = 10 * 1024 * 1024  # 10 MB


# Configuração do Tesseract
if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
else:
    pytesseract.pytesseract.tesseract_cmd = "tesseract"


# =========================================================
# CARREGAMENTO DOS MODELOS
# =========================================================

if not CAMINHO_MODELO_TEXTO.is_file():
    raise FileNotFoundError(
        f"Modelo textual não encontrado: {CAMINHO_MODELO_TEXTO}"
    )

if not CAMINHO_MODELO_IMAGEM.is_file():
    raise FileNotFoundError(
        f"Modelo visual não encontrado: {CAMINHO_MODELO_IMAGEM}"
    )

artefato_texto = joblib.load(CAMINHO_MODELO_TEXTO)

modelo_texto = artefato_texto["modelo"]
colunas_esperadas = artefato_texto["colunas"]

modelo_imagem = tf.keras.models.load_model(
    CAMINHO_MODELO_IMAGEM
)


# =========================================================
# API
# =========================================================

app = FastAPI(
    title="API Classificadora de Documentos",
    description=(
        "Classificação de documentos por texto, imagem "
        "e integração dos dois modelos."
    ),
    version="1.0.0",
)


# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================

def normalizar_texto(texto: str) -> str:
    """
    Converte o texto para minúsculas e remove acentos.
    """
    texto = str(texto).lower()
    texto = sem_acento(texto)
    return texto


def extrair_mrz_do_texto(texto: str):
    """
    Procura linhas semelhantes à MRZ no texto extraído pelo OCR.
    """

    linhas = []

    for linha in texto.upper().splitlines():

        linha_limpa = re.sub(
            r"[^A-Z0-9<]",
            "",
            linha
        )

        if len(linha_limpa) >= 28 and linha_limpa.count("<") >= 3:
            linhas.append(linha_limpa)

    if not linhas:
        return 0, ""

    for linha in linhas:

        resultado = re.match(
            r"^.{0,2}?P[<A-Z]([A-Z]{3})",
            linha
        )

        if resultado:
            return 1, resultado.group(1)

    for linha in linhas:

        resultado = re.search(
            r"[0-9<]([A-Z]{3})[0-9OIL]{6}",
            linha
        )

        if resultado:
            return 1, resultado.group(1)

    return 1, ""


def extrair_features_texto(texto: str) -> dict:
    """
    Transforma o texto nas características utilizadas
    pelo classificador textual.
    """

    texto_normalizado = normalizar_texto(texto)

    features = {}

    for palavra in PALAVRAS:

        termo = normalizar_texto(palavra)

        features[palavra] = int(
            termo in texto_normalizado
        )

    rotulos_normalizados = [
        normalizar_texto(rotulo)
        for rotulo in ROTULOS
    ]

    features["rotulos_passaporte"] = sum(
        termo in texto_normalizado
        for termo in rotulos_normalizados
    )

    mrz, pais = extrair_mrz_do_texto(texto)

    features["mrz"] = mrz
    features["paisBrasil"] = int(pais == "BRA")

    features["mrzEstrangeiro"] = int(
        mrz == 1
        and len(pais) == 3
        and pais != "BRA"
    )

    return features


def classificar_texto(texto: str) -> dict:
    """
    Executa a classificação com o modelo textual.
    """

    if not texto or not texto.strip():
        raise HTTPException(
            status_code=400,
            detail="O texto informado está vazio."
        )

    features = extrair_features_texto(texto)

    df = pd.DataFrame([features])

    try:
        df = df[colunas_esperadas]
    except KeyError as erro:
        raise HTTPException(
            status_code=500,
            detail=f"Característica ausente no modelo textual: {erro}"
        )

    classe = modelo_texto.predict(df)[0]

    resultado = {
        "classe": str(classe),
        "caracteristicas": features,
    }

    if hasattr(modelo_texto, "predict_proba"):

        probabilidades = modelo_texto.predict_proba(df)[0]

        resultado["confianca"] = round(
            float(np.max(probabilidades)),
            4
        )

        resultado["probabilidades"] = {
            str(nome): round(float(probabilidade), 4)
            for nome, probabilidade in zip(
                modelo_texto.classes_,
                probabilidades
            )
        }

    return resultado


def extrair_texto_imagem(img: np.ndarray):
    """
    Corrige a orientação e executa o OCR.
    """

    img_orientada = orientar(img)

    texto_extraido = ocr(
        preparar(img_orientada, 2000)
    )

    mrz, pais = ler_mrz(img_orientada)

    return img_orientada, texto_extraido, mrz, pais


def classificar_imagem(img: np.ndarray) -> dict:
    """
    Executa a classificação visual com EfficientNetB0.
    """

    imagem_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    imagem_redimensionada = cv2.resize(
        imagem_rgb,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    lote = np.expand_dims(
        imagem_redimensionada.astype(np.float32),
        axis=0
    )

    probabilidades = modelo_imagem.predict(
        lote,
        verbose=0
    )[0]

    if len(probabilidades) != len(CLASSES_IMAGEM):
        raise HTTPException(
            status_code=500,
            detail="A quantidade de saídas do modelo visual não corresponde às classes configuradas."
        )

    indice = int(np.argmax(probabilidades))

    return {
        "classe": CLASSES_IMAGEM[indice],
        "confianca": round(
            float(probabilidades[indice]),
            4
        ),
        "probabilidades": {
            classe: round(float(probabilidade), 4)
            for classe, probabilidade in zip(
                CLASSES_IMAGEM,
                probabilidades
            )
        },
    }


async def carregar_imagem(arquivo: UploadFile) -> np.ndarray:
    """
    Lê e valida a imagem enviada pelo usuário.
    """

    conteudo = await arquivo.read()

    if not conteudo:
        raise HTTPException(
            status_code=400,
            detail="O arquivo enviado está vazio."
        )

    if len(conteudo) > LIMITE_IMAGEM_BYTES:
        raise HTTPException(
            status_code=413,
            detail="A imagem ultrapassa o limite de 10 MB."
        )

    array = np.frombuffer(
        conteudo,
        dtype=np.uint8
    )

    imagem = cv2.imdecode(
        array,
        cv2.IMREAD_COLOR
    )

    if imagem is None:
        raise HTTPException(
            status_code=400,
            detail="Não foi possível abrir a imagem enviada."
        )

    return imagem


def comparar_classes(classe_texto: str, classe_imagem: str) -> dict:
    """
    Normaliza os nomes das classes e verifica se os modelos concordam.
    """

    equivalencia_texto = {
        "passaporte_br": "brasileiro",
        "brasileiro": "brasileiro",
        "estrangeiro": "estrangeiro",
        "nao_passaporte": "invalido",
        "invalido": "invalido",
    }

    equivalencia_imagem = {
        "passaporte_br": "brasileiro",
        "brasileiro": "brasileiro",
        "estrangeiro": "estrangeiro",
        "nao_passaporte": "invalido",
        "invalido": "invalido",
    }

    classe_textual_normalizada = equivalencia_texto.get(
        classe_texto,
        classe_texto
    )

    classe_visual_normalizada = equivalencia_imagem.get(
        classe_imagem,
        classe_imagem
    )

    concordam = (
        classe_textual_normalizada == classe_visual_normalizada
    )

    return {
        "concordam": concordam,
        "resultado": (
            "modelos_concordam"
            if concordam
            else "divergencia_entre_modelos"
        ),
        "classe_textual": classe_textual_normalizada,
        "classe_visual": classe_visual_normalizada,
    }


# =========================================================
# ROTAS GERAIS
# =========================================================

@app.get("/")
def inicio():

    return {
        "status": "API funcionando",
        "mensagem": "Classificador de documentos disponível."
    }


@app.get("/health")
def health():

    return {
        "status": "ok",
        "modelo_textual_carregado": modelo_texto is not None,
        "modelo_visual_carregado": modelo_imagem is not None,
    }


# =========================================================
# MODO 1 - SOMENTE TEXTO (IMAGEM + OCR)
# =========================================================

@app.post("/predict/texto")
async def predict_texto(
    arquivo: UploadFile = File(...)
):

    imagem = await carregar_imagem(arquivo)

    img_orientada, texto_ocr, mrz, pais = (
        extrair_texto_imagem(imagem)
    )

    if not texto_ocr or not texto_ocr.strip():
        raise HTTPException(
            status_code=422,
            detail=(
                "Não foi possível extrair texto da imagem pelo OCR. "
                "Envie uma imagem mais nítida e com o documento visível."
            )
        )

    resultado = classificar_texto(texto_ocr)

    return {
        "modo": "somente_texto",
        "ocr": {
            "texto_extraido": texto_ocr,
            "mrz_encontrada": bool(mrz),
            "pais_mrz": pais,
        },
        "classificacao_textual": resultado,
    }


# =========================================================
# MODO 2 - SOMENTE IMAGEM
# =========================================================

@app.post("/predict/imagem")
async def predict_imagem(
    arquivo: UploadFile = File(...)
):

    imagem = await carregar_imagem(arquivo)

    img_orientada = orientar(imagem)

    resultado_visual = classificar_imagem(
        img_orientada
    )

    return {
        "modo": "somente_imagem",
        "classificacao_imagem": resultado_visual,
    }


# =========================================================
# MODO 3 - TEXTO + IMAGEM
# =========================================================


@app.post("/predict/completo")
async def predict_completo(
    arquivo: UploadFile = File(...)
):

    imagem = await carregar_imagem(arquivo)

    img_orientada, texto_ocr, mrz, pais = (
        extrair_texto_imagem(imagem)
    )

    if not texto_ocr or not texto_ocr.strip():
        raise HTTPException(
            status_code=422,
            detail=(
                "Não foi possível extrair texto da imagem. "
                "Não foi possível realizar a comparação "
                "entre os modelos."
            )
        )

    resultado_texto = classificar_texto(
        texto_ocr
    )

    resultado_visual = classificar_imagem(
        img_orientada
    )

    comparacao = comparar_classes(
        resultado_texto["classe"],
        resultado_visual["classe"]
    )

    return {
        "modo": "texto_e_imagem",

        "ocr": {
            "texto_extraido": texto_ocr,
            "mrz_encontrada": bool(mrz),
            "pais_mrz": pais,
        },

        "classificacao_textual": resultado_texto,

        "classificacao_visual": resultado_visual,

        "comparacao": comparacao,
    }

