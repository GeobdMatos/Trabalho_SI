import csv
import os
from pathlib import Path
import re
import shutil
import warnings

import cv2
import numpy as np
import pandas as pd
import pytesseract

warnings.filterwarnings("ignore", category=FutureWarning)

try:  # opcional: só é usado se a leitura própria da MRZ não achar o país
    from passporteye import read_mrz
except Exception:
    read_mrz = None

# Caminhos relativos a ESTE arquivo
BASE_DIR = Path(__file__).resolve().parents[2]
PASTA_DATASET = BASE_DIR / "dados" / "dataset"
CSV_SAIDA = BASE_DIR / "dados" / "features.csv"
SEPARADOR = ";"  # o Excel em português separa colunas por ponto e vírgula
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ALVO_POR_CLASSE = 100

if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
else:
    pytesseract.pytesseract.tesseract_cmd = "tesseract"

# Palavras-chave do texto (mesmas do Extrair.py)
PALAVRAS = [
    "republica",
    "federativa",
    "brasil",
    "filiacao",
    "filiation",
    "titular",
    "identidade",
    "emissor",
]

# Rótulos que aparecem na página de dados de qualquer passaporte (usado para achar a rotação
# certa e como feature para separar passaporte estrangeiro de documento inválido)
ROTULOS = [
    "passaporte",
    "passport",
    "pasaporte",
    "passeport",
    "surname",
    "sobrenome",
    "given names",
    "nationality",
    "nacionalidade",
    "date of birth",
    "date of expiry",
    "date of issue",
    "place of birth",
    "authority",
    "issuing country",
    "type",
]

HEADERS = ["nome_arquivo"] + PALAVRAS + [
    "rotulos_passaporte",
    "mrz",
    "paisBrasil",
    "mrzEstrangeiro",
    "classe",
]
CLASSES = ("brasileiro", "estrangeiro", "invalido")


def sem_acento(t):
    for a, b in zip("áàâãéêíóôõúüç", "aaaaeeiooouuc"):
        t = t.replace(a, b)
    return t


def ler_imagem(caminho):
    # np.fromfile aceita caminhos com acento no Windows (cv2.imread não)
    return cv2.imdecode(np.fromfile(caminho, dtype=np.uint8), cv2.IMREAD_COLOR)


def redimensionar(img, lado):
    h, w = img.shape[:2]
    f = lado / max(h, w)
    return cv2.resize(
        img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    )


def preparar(img, lado, clahe=False):
    # CLAHE só ajuda na faixa da MRZ; no texto comum atrapalhava (perdia "republica federativa")
    cinza = cv2.cvtColor(redimensionar(img, lado), cv2.COLOR_BGR2GRAY)
    if clahe:
        cinza = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cinza)
    return cinza


def ocr(img, config="--psm 6"):
    texto = pytesseract.image_to_string(img, lang="eng", config=config, timeout=60)
    return sem_acento(" ".join(texto.split()).lower())


def pontuacao(texto):
    return sum(termo in texto for termo in ROTULOS + PALAVRAS)


ROTACOES = [
    None,
    cv2.ROTATE_180,
    cv2.ROTATE_90_CLOCKWISE,
    cv2.ROTATE_90_COUNTERCLOCKWISE,
]


def orientar(img):
    """Testa 0, 180, 90 e 270 graus num OCR rápido e devolve a imagem na melhor orientação."""
    melhor, melhor_p = img, -1
    for rot in ROTACOES:
        cand = img if rot is None else cv2.rotate(img, rot)
        p = pontuacao(ocr(preparar(cand, 1100)))
        if p > melhor_p:
            melhor, melhor_p = cand, p
        if p >= 6:  # já está certo, não precisa testar as outras
            break
    return melhor


def linhas_mrz(img):
    """OCR só da faixa de baixo (onde fica a MRZ), só com A-Z, 0-9 e <."""
    h = img.shape[0]
    faixa = preparar(img[int(h * 0.70) :, :], 2000, clahe=True)
    cfg = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
    texto = pytesseract.image_to_string(faixa, lang="eng", config=cfg, timeout=60)
    linhas = [re.sub(r"[^A-Z0-9<]", "", l.upper()) for l in texto.splitlines()]
    return [l for l in linhas if len(l) >= 28 and l.count("<") >= 3]


def ler_mrz(img):
    """Devolve (achou_mrz, codigo_do_pais_emissor ou '')."""
    linhas = linhas_mrz(img)
    if not linhas:
        return 0, ""
    for l in linhas:
        m = re.match(r"^.{0,2}?P[<A-Z]([A-Z]{3})", l)
        if m:
            return 1, m.group(1)
    for l in linhas:  # linha 2: ...número + dígito + NACIONALIDADE + nascimento(6 dígitos)
        m = re.search(r"[0-9<]([A-Z]{3})[0-9OIL]{6}", l)
        if m:
            return 1, m.group(1)
    return 1, ""


class ExtratorPassaportes:
    def __init__(self, mover_pastas=True, validar_balanceamento=True):
        self.mover_pastas = mover_pastas
        self.validar_balanceamento = validar_balanceamento
        self.imagens = []

        if not PASTA_DATASET.is_dir():
            raise SystemExit(f"Pasta não encontrada: {PASTA_DATASET}")

        self.rotulos = self.carregarRotulos()
        self.listarImagens(str(PASTA_DATASET))
        print(f"Imagens encontradas: {len(self.imagens)}")
        self.inicializarCSV()

    @staticmethod
    def normalizarClasse(valor):
        v = sem_acento(str(valor).strip().lower()).replace("_", " ")
        if v.startswith("brasil"):
            return "brasileiro"
        if v.startswith("estrangeir"):
            return "estrangeiro"
        if v.startswith(("invalid", "nao")) or "outro" in v:
            return "invalido"
        return ""

    def carregarRotulos(self):
        # Mantém a coluna 'classe' que você já preencheu no features.csv
        if not CSV_SAIDA.is_file():
            return {}
        try:
            df = pd.read_csv(
                CSV_SAIDA, sep=None, engine="python", dtype=str, encoding="utf-8-sig"
            )
        except Exception:
            return {}
        df.columns = [c.strip().lower() for c in df.columns]
        if "classe" not in df.columns or "nome_arquivo" not in df.columns:
            return {}
        rotulos = {}
        for nome, classe in zip(df["nome_arquivo"].fillna(""), df["classe"].fillna("")):
            c = self.normalizarClasse(classe)
            if c:
                rotulos[nome.strip()] = c
        print(f"Classes já preenchidas no features.csv e mantidas: {len(rotulos)}")
        return rotulos

    def inicializarCSV(self):
        self.csv_path = str(CSV_SAIDA)
        if os.path.exists(self.csv_path):
            os.remove(self.csv_path)
        with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=HEADERS, delimiter=SEPARADOR).writeheader()

    def organizarPorPasta(self):
        """Move cada imagem processada para dataset/<classe>/<nome_arquivo>."""
        for classe in CLASSES:
            (PASTA_DATASET / classe).mkdir(parents=True, exist_ok=True)

        movidos = 0
        for caminho_str in list(self.imagens):
            origem = Path(caminho_str)
            classe = self.rotulos.get(origem.name, "")
            if not classe or not origem.exists():
                continue
            destino = PASTA_DATASET / classe / origem.name
            if origem.resolve() != destino.resolve():
                shutil.move(str(origem), str(destino))
                movidos += 1

        # Atualiza a lista para refletir os caminhos finais
        self.imagens = []
        self.listarImagens(str(PASTA_DATASET))
        print(f"Imagens organizadas em subpastas: {movidos} movidas.")

    def verificarBalanceamento(self):
        """Confere se há exatamente ALVO_POR_CLASSE (100) imagens por classe."""
        df = pd.read_csv(self.csv_path, sep=SEPARADOR, encoding="utf-8-sig")
        contagem = df["classe"].fillna("").value_counts()
        print("\nContagem por classe no features.csv:")
        print(contagem.to_string())

        faltantes = [c for c in CLASSES if int(contagem.get(c, 0)) != ALVO_POR_CLASSE]
        if faltantes or len(df) != ALVO_POR_CLASSE * len(CLASSES):
            print(
                f"\nAviso: alvo é {ALVO_POR_CLASSE} por classe "
                f"({ALVO_POR_CLASSE * len(CLASSES)} no total)."
            )
            for c in CLASSES:
                qtd = int(contagem.get(c, 0))
                diff = ALVO_POR_CLASSE - qtd
                if diff > 0:
                    print(f"  - '{c}': faltam {diff} imagem(ns)")
                elif diff < 0:
                    print(f"  - '{c}': sobram {abs(diff)} imagem(ns)")
        else:
            print(f"\nDataset balanceado: {ALVO_POR_CLASSE} imagens em cada classe!")

    def iniciar(self):
        extraidas = falhas = 0
        contagem = {"paisBrasil": 0, "mrzEstrangeiro": 0, "mrz": 0}

        for url in self.imagens:
            try:
                features = self.extrairFeatures(url)
                if features is None:
                    falhas += 1
                    continue
                self.salvarCSV(features)
                extraidas += 1
                for k in contagem:
                    contagem[k] += features[k]
            except Exception as err:
                print("  erro:", err)
                falhas += 1

        if self.mover_pastas:
            self.organizarPorPasta()

        if self.validar_balanceamento:
            self.verificarBalanceamento()

        print("\n" + "=" * 45)
        print("RESUMO")
        print("=" * 45)
        print(f"Imagens encontradas : {len(self.imagens)}")
        print(f"Extraídas (no CSV)  : {extraidas}")
        print(f"Com falha / puladas : {falhas}")
        print(f"Com MRZ lida        : {contagem['mrz']}")
        print(f"MRZ indica Brasil   : {contagem['paisBrasil']}")
        print(f"MRZ de outro país   : {contagem['mrzEstrangeiro']}")
        print(f"CSV salvo em: {self.csv_path}")

    def extrairFeatures(self, url):
        print(f"Lendo Imagem: {url}")
        img = ler_imagem(url)
        if img is None:
            print("  Não foi possível ler")
            return None

        img = orientar(img)  # corrige imagens viradas (90, 180 ou 270 graus)
        texto = ocr(preparar(img, 2000))

        features = {"nome_arquivo": os.path.basename(url)}
        for p in PALAVRAS:
            features[p] = int(p in texto)
        features["rotulos_passaporte"] = sum(t in texto for t in ROTULOS)

        mrz, pais = ler_mrz(img)
        if not pais and read_mrz is not None:  # reserva: PassportEye
            try:
                m = read_mrz(url)
                if m is not None:
                    mrz, pais = 1, str(m.to_dict().get("country", ""))
            except Exception:
                pass

        features["mrz"] = mrz
        features["paisBrasil"] = int(pais == "BRA")
        features["mrzEstrangeiro"] = int(mrz == 1 and len(pais) == 3 and pais != "BRA")
        nome = os.path.basename(url)
        features["classe"] = self.rotulos.get(nome)
        return features

    def salvarCSV(self, features):
        with open(self.csv_path, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=HEADERS, delimiter=SEPARADOR).writerow(features)

    def listarImagens(self, pasta):
        for nome in sorted(os.listdir(pasta)):
            caminho = os.path.join(pasta, nome)
            if os.path.isfile(caminho):
                if Path(caminho).suffix.lower() in EXTENSOES:
                    self.imagens.append(caminho)
            elif os.path.isdir(caminho):
                self.listarImagens(caminho)


if __name__ == "__main__":
    ExtratorPassaportes().iniciar()