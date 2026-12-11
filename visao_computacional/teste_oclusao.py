from pathlib import Path
import csv


import cv2
import numpy as np
import tensorflow as tf

from carregar_dataset import preparar_dataset


# ============================================================
# CONFIGURAÇÕES
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
CAMINHO_MODELO = BASE_DIR / "modelos" / "EfficientNetB0_transfer.keras"
PASTA_RESULTADOS = BASE_DIR / "resultados" / "oclusao"
PASTA_DATASET_DIVIDIDO = BASE_DIR / "dataset_dividido"

CLASSES = ["passaporte_br", "estrangeiro", "nao_passaporte"]

# Quatro imagens: a já analisada (11) + três novas.
INDICES_IMAGENS = [11, 4, 16, 31]

TAMANHO_BLOCO = 16
PASSO = 8
TAMANHO_LOTE = 16
VALOR_OCLUSAO = 127.5

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def localizar_pasta_teste():
    for nome in ("teste", "test"):
        pasta = PASTA_DATASET_DIVIDIDO / nome
        if pasta.is_dir():
            return pasta
    raise FileNotFoundError(
        f"Não encontrei a pasta teste/test em {PASTA_DATASET_DIVIDIDO}"
    )


def listar_imagens_originais():
    """Lista na mesma ordem esperada pelo image_dataset_from_directory."""
    pasta_teste = localizar_pasta_teste()
    caminhos = []

    for classe in CLASSES:
        pasta_classe = pasta_teste / classe
        if not pasta_classe.is_dir():
            raise FileNotFoundError(f"Pasta de classe não encontrada: {pasta_classe}")

        arquivos = sorted(
            [p for p in pasta_classe.iterdir()
             if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM],
            key=lambda p: p.name.lower()
        )
        caminhos.extend(arquivos)

    return caminhos


def ler_original(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError(f"Não foi possível abrir: {caminho}")
    return imagem


def analisar_imagem(modelo, imagem_modelo, caminho_original, rotulo_real, indice):
    classe_real = CLASSES[rotulo_real]
    original = ler_original(caminho_original)
    altura_original, largura_original = original.shape[:2]
    altura, largura = imagem_modelo.shape[:2]

    previsao_original = modelo.predict(
        np.expand_dims(imagem_modelo, axis=0), verbose=0
    )[0]
    indice_classe = int(np.argmax(previsao_original))
    classe_prevista = CLASSES[indice_classe]
    confianca_original = float(previsao_original[indice_classe])

    posicoes = []
    lotes = []
    for y in range(0, altura - TAMANHO_BLOCO + 1, PASSO):
        for x in range(0, largura - TAMANHO_BLOCO + 1, PASSO):
            modificada = imagem_modelo.copy()
            modificada[y:y + TAMANHO_BLOCO, x:x + TAMANHO_BLOCO] = VALOR_OCLUSAO
            lotes.append(modificada)
            posicoes.append((x, y))

    soma = np.zeros((altura, largura), dtype=np.float32)
    contagem = np.zeros((altura, largura), dtype=np.float32)
    linhas_csv = []

    for inicio in range(0, len(lotes), TAMANHO_LOTE):
        fim = min(inicio + TAMANHO_LOTE, len(lotes))
        previsoes = modelo.predict(
            np.asarray(lotes[inicio:fim], dtype=np.float32), verbose=0
        )

        for deslocamento, previsao in enumerate(previsoes):
            x, y = posicoes[inicio + deslocamento]
            confianca_ocultada = float(previsao[indice_classe])
            queda = confianca_original - confianca_ocultada

            regiao = np.s_[y:y + TAMANHO_BLOCO, x:x + TAMANHO_BLOCO]
            soma[regiao] += queda
            contagem[regiao] += 1

            linhas_csv.append({
                "x_modelo": x,
                "y_modelo": y,
                "x_original_aprox": round(x * largura_original / largura),
                "y_original_aprox": round(y * altura_original / altura),
                "confianca_apos_oclusao": round(confianca_ocultada, 6),
                "queda_confianca": round(queda, 6),
            })

    mapa = np.divide(
        soma, contagem, out=np.zeros_like(soma), where=contagem > 0
    )
    mapa_positivo = np.maximum(mapa, 0)
    maximo = float(mapa_positivo.max())
    mapa_normalizado = mapa_positivo / maximo if maximo > 0 else mapa_positivo

    # Ampliação somente para visualização; a inferência continua em 224x224.
    mapa_ampliado = cv2.resize(
        mapa_normalizado,
        (largura_original, altura_original),
        interpolation=cv2.INTER_CUBIC
    )
    mapa_ampliado = np.clip(mapa_ampliado, 0, 1)
    mapa_colorido = cv2.applyColorMap(
        np.uint8(mapa_ampliado * 255), cv2.COLORMAP_JET
    )
    sobreposicao = cv2.addWeighted(original, 0.60, mapa_colorido, 0.40, 0)

    pasta_saida = PASTA_RESULTADOS / f"indice_{indice:02d}_{classe_real}"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(pasta_saida / "imagem_original.jpg"), original,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(pasta_saida / "mapa_oclusao.jpg"), mapa_colorido,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(pasta_saida / "sobreposicao_oclusao.jpg"), sobreposicao,
                [cv2.IMWRITE_JPEG_QUALITY, 95])

    caminho_csv = pasta_saida / "resultados_oclusao.csv"
    with open(caminho_csv, "w", newline="", encoding="utf-8-sig") as arquivo:
        campos = [
            "x_modelo", "y_modelo", "x_original_aprox", "y_original_aprox",
            "confianca_apos_oclusao", "queda_confianca"
        ]
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas_csv)

    resumo = {
        "indice_teste": indice,
        "arquivo": caminho_original.name,
        "classe_real": classe_real,
        "classe_prevista": classe_prevista,
        "acertou": classe_real == classe_prevista,
        "confianca_original": round(confianca_original, 6),
        "resolucao_original": f"{largura_original}x{altura_original}",
        "regioes_analisadas": len(posicoes),
        "maior_queda_confianca": round(max(r["queda_confianca"] for r in linhas_csv), 6),
        "queda_media_confianca": round(
            float(np.mean([r["queda_confianca"] for r in linhas_csv])), 6
        ),
        "pasta_resultado": str(pasta_saida)
    }

    print("\n--- Imagem concluída ---")
    for chave, valor in resumo.items():
        print(f"{chave}: {valor}")
    return resumo


def main():
    if not CAMINHO_MODELO.is_file():
        raise FileNotFoundError(f"Modelo não encontrado: {CAMINHO_MODELO}")

    print("Carregando modelo...")
    modelo = tf.keras.models.load_model(CAMINHO_MODELO)

    print("Carregando conjunto de teste...")
    _, _, teste = preparar_dataset()

    imagens_teste = []
    rotulos_teste = []
    for imagens, rotulos in teste:
        imagens_teste.extend(imagens.numpy())
        rotulos_teste.extend(rotulos.numpy())

    caminhos = listar_imagens_originais()

    if len(caminhos) != len(imagens_teste):
        raise ValueError(
            f"Quantidade diferente: {len(caminhos)} arquivos e "
            f"{len(imagens_teste)} imagens no dataset. Verifique shuffle=False."
        )

    # Confere se a ordem dos arquivos e os rótulos do carregador coincidem.
    for i, caminho in enumerate(caminhos):
        classe_pela_pasta = caminho.parent.name
        rotulo_esperado = CLASSES.index(classe_pela_pasta)
        if int(rotulos_teste[i]) != rotulo_esperado:
            raise ValueError(
                f"Ordem/rótulo divergente no índice {i}: arquivo em "
                f"{classe_pela_pasta}, rótulo do carregador "
                f"{CLASSES[int(rotulos_teste[i])]}. Não vou gerar mapas "
                "potencialmente associados à imagem errada."
            )

    for indice in INDICES_IMAGENS:
        if not 0 <= indice < len(imagens_teste):
            raise IndexError(f"Índice {indice} fora do intervalo do teste.")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    resumos = []

    for numero, indice in enumerate(INDICES_IMAGENS, start=1):
        caminho = caminhos[indice]
        rotulo = int(rotulos_teste[indice])
        print(f"\n\n========== ANÁLISE {numero}/{len(INDICES_IMAGENS)} ==========")
        print(f"Índice: {indice} | Arquivo: {caminho.name}")
        resumos.append(
            analisar_imagem(
                modelo,
                np.asarray(imagens_teste[indice], dtype=np.float32).copy(),
                caminho,
                rotulo,
                indice
            )
        )

    # Resumo consolidado em CSV.
    caminho_resumo = PASTA_RESULTADOS / "resumo_comparativo.csv"
    with open(caminho_resumo, "w", newline="", encoding="utf-8-sig") as arquivo:
        campos = list(resumos[0].keys())
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(resumos)

    print("\n\n==============================================")
    print("ANÁLISE DAS QUATRO IMAGENS CONCLUÍDA")
    print("Resumo:", caminho_resumo)
    print("==============================================")


if __name__ == "__main__":
    main()
