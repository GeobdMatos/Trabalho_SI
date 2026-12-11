
from pathlib import Path
import csv

import cv2
import numpy as np
import tensorflow as tf

from carregar_dataset import preparar_dataset


# =========================================================
# CONFIGURAÇÕES
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PASTA_MODELOS = BASE_DIR / "modelos"

PASTA_SAIDA = (
    BASE_DIR / "resultados" / "grad_cam_comparacao"
)

PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "passaporte_br",
    "estrangeiro",
    "nao_passaporte"
]

# None = processar TODAS as imagens do conjunto de teste.
# Para testar apenas algumas, use, por exemplo: [0, 1, 2]
INDICES_IMAGENS = None


# Configurações dos dois modelos
MODELOS = {
    "MobileNetV2": {
        "arquivo": "MobileNetV2_transfer.keras",
        "nome_base": "mobilenetv2",
        "camada_conv": "out_relu",
        "preprocessamento": "mobilenet"
    },

    "EfficientNetB0": {
        "arquivo": "EfficientNetB0_transfer.keras",
        "nome_base": "efficientnetb0",
        "camada_conv": "top_conv",
        "preprocessamento": "efficientnet"
    }
}


# =========================================================
# LOCALIZAR A REDE BASE
# =========================================================

def localizar_base_model(modelo, nome_esperado):

    for camada in modelo.layers:

        if isinstance(camada, tf.keras.Model):

            nome = camada.name.lower()

            if nome_esperado in nome:
                return camada

    nomes = [camada.name for camada in modelo.layers]

    raise ValueError(
        f"Não encontrei a rede base '{nome_esperado}'. "
        f"Camadas encontradas: {nomes}"
    )


# =========================================================
# CARREGAR MODELO E PREPARAR GRAD-CAM
# =========================================================

def carregar_modelo_grad_cam(nome, configuracao):

    caminho = PASTA_MODELOS / configuracao["arquivo"]

    print(f"\nCarregando modelo: {nome}")
    print("Caminho:", caminho)

    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {caminho}"
        )

    modelo = tf.keras.models.load_model(caminho)

    base_model = localizar_base_model(
        modelo,
        configuracao["nome_base"]
    )

    camada_conv = base_model.get_layer(
        configuracao["camada_conv"]
    )

    modelo_intermediario = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            camada_conv.output,
            base_model.output
        ]
    )

    augmentation = modelo.get_layer(
        "data_augmentation"
    )

    pooling = modelo.get_layer(
        "global_average_pooling2d"
    )

    dropout = modelo.get_layer(
        "dropout"
    )

    classificador = modelo.get_layer(
        "classificador"
    )

    return {
        "modelo": modelo,
        "base": base_model,
        "intermediario": modelo_intermediario,
        "augmentation": augmentation,
        "pooling": pooling,
        "dropout": dropout,
        "classificador": classificador,
        "preprocessamento": configuracao["preprocessamento"]
    }


# =========================================================
# CALCULAR GRAD-CAM
# =========================================================

def calcular_grad_cam(imagem, componentes):

    imagem = tf.cast(imagem, tf.float32)

    imagem = tf.expand_dims(
        imagem,
        axis=0
    )

    with tf.GradientTape() as tape:

        # Aplicar o mesmo augmentation do modelo,
        # sem modificações aleatórias durante a análise.
        x = componentes["augmentation"](
            imagem,
            training=False
        )

        # Pré-processamento específico da MobileNetV2.
        # A EfficientNetB0 já realiza seu processamento
        # internamente.
        if componentes["preprocessamento"] == "mobilenet":

            x = tf.keras.applications.mobilenet_v2.preprocess_input(
                x
            )

        # Obter ativações da camada convolucional
        # e saída da rede base.
        ativacoes, saida_base = componentes["intermediario"](
            x,
            training=False
        )

        # Reproduzir a cabeça classificadora original.
        x = componentes["pooling"](saida_base)

        x = componentes["dropout"](
            x,
            training=False
        )

        previsoes = componentes["classificador"](x)

        # Selecionar a classe prevista pelo modelo.
        indice_classe = tf.argmax(
            previsoes[0]
        )

        pontuacao = previsoes[:, indice_classe]

    # Calcular gradientes da classe em relação
    # às ativações da camada convolucional.
    gradientes = tape.gradient(
        pontuacao,
        ativacoes
    )

    if gradientes is None:

        raise RuntimeError(
            "Não foi possível calcular os gradientes. "
            "Verifique a camada convolucional selecionada."
        )

    # Média dos gradientes em altura e largura.
    pesos = tf.reduce_mean(
        gradientes,
        axis=(0, 1, 2)
    )

    ativacoes = ativacoes[0]

    # Combinação ponderada dos mapas de ativação.
    mapa = tf.reduce_sum(
        ativacoes * pesos,
        axis=-1
    )

    # Manter somente contribuições positivas.
    mapa = tf.maximum(
        mapa,
        0
    )

    # Normalizar entre 0 e 1.
    valor_maximo = tf.reduce_max(mapa)

    mapa = tf.math.divide_no_nan(
        mapa,
        valor_maximo
    )

    return mapa.numpy(), previsoes.numpy()[0]


# =========================================================
# SALVAR IMAGEM ORIGINAL, MAPA E SOBREPOSIÇÃO
# =========================================================

def salvar_resultados(
    imagem,
    mapa_calor,
    pasta,
    prefixo
):

    pasta.mkdir(
        parents=True,
        exist_ok=True
    )

    imagem_rgb = np.clip(
        imagem,
        0,
        255
    ).astype(np.uint8)

    imagem_bgr = cv2.cvtColor(
        imagem_rgb,
        cv2.COLOR_RGB2BGR
    )

    altura, largura = imagem_rgb.shape[:2]

    # Redimensionar o mapa para o tamanho da imagem.
    mapa = cv2.resize(
        mapa_calor,
        (largura, altura)
    )

    mapa_uint8 = np.uint8(
        255 * mapa
    )

    # Aplicar escala de cores.
    mapa_colorido = cv2.applyColorMap(
        mapa_uint8,
        cv2.COLORMAP_JET
    )

    # Sobrepor mapa e imagem original.
    sobreposicao = cv2.addWeighted(
        imagem_bgr,
        0.60,
        mapa_colorido,
        0.40,
        0
    )

    # Salvar os três resultados.
    cv2.imwrite(
        str(pasta / f"{prefixo}_original.jpg"),
        imagem_bgr
    )

    cv2.imwrite(
        str(pasta / f"{prefixo}_gradcam.jpg"),
        mapa_colorido
    )

    cv2.imwrite(
        str(pasta / f"{prefixo}_sobreposicao.jpg"),
        sobreposicao
    )


# =========================================================
# EXECUÇÃO PRINCIPAL
# =========================================================

def main():

    print("\n======================================")
    print("       COMPARAÇÃO GRAD-CAM")
    print("======================================")

    # -----------------------------------------------------
    # 1. CARREGAR DATASET DE TESTE
    # -----------------------------------------------------

    print("\nCarregando dataset de teste...")

    _, _, teste = preparar_dataset()

    imagens_teste = []
    rotulos_teste = []

    for imagens, rotulos in teste:

        imagens_teste.extend(
            imagens.numpy()
        )

        rotulos_teste.extend(
            rotulos.numpy()
        )

    print(
        "\nTotal de imagens no teste:",
        len(imagens_teste)
    )

    # -----------------------------------------------------
    # 2. DEFINIR QUAIS IMAGENS SERÃO PROCESSADAS
    # -----------------------------------------------------

    if INDICES_IMAGENS is None:

        indices_processar = list(
            range(len(imagens_teste))
        )

    else:

        indices_processar = list(
            INDICES_IMAGENS
        )

    if not indices_processar:

        raise ValueError(
            "Nenhum índice de imagem foi selecionado."
        )

    for indice in indices_processar:

        if indice < 0 or indice >= len(imagens_teste):

            raise IndexError(
                f"Índice {indice} fora do conjunto de teste "
                f"(total: {len(imagens_teste)})."
            )

    print(
        "Imagens que serão processadas:",
        len(indices_processar)
    )

    # -----------------------------------------------------
    # 3. CARREGAR OS DOIS MODELOS
    # -----------------------------------------------------

    componentes_modelos = {}

    for nome, configuracao in MODELOS.items():

        componentes_modelos[nome] = (
            carregar_modelo_grad_cam(
                nome,
                configuracao
            )
        )

    # -----------------------------------------------------
    # 4. PROCESSAR AS IMAGENS
    # -----------------------------------------------------

    registros = []

    for indice in indices_processar:

        imagem = imagens_teste[indice]

        rotulo_real = int(
            rotulos_teste[indice]
        )

        classe_real = CLASSES[rotulo_real]

        pasta_imagem = (
            PASTA_SAIDA
            / f"imagem_{indice:02d}_{classe_real}"
        )

        pasta_imagem.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\n--------------------------------------")

        print(
            f"Imagem {indice} | "
            f"Classe real: {classe_real}"
        )

        # Executar Grad-CAM para cada modelo.
        for nome_modelo, componentes in componentes_modelos.items():

            mapa, previsoes = calcular_grad_cam(
                imagem,
                componentes
            )

            indice_previsto = int(
                np.argmax(previsoes)
            )

            classe_prevista = CLASSES[
                indice_previsto
            ]

            confianca = float(
                previsoes[indice_previsto]
            )

            if indice_previsto == rotulo_real:

                resultado = "acerto"

            else:

                resultado = "erro"

            # Nome utilizado nos arquivos.
            prefixo = nome_modelo.lower()

            # Salvar imagens.
            salvar_resultados(
                imagem,
                mapa,
                pasta_imagem,
                prefixo
            )

            # Registrar resultado.
            registros.append({

                "indice_imagem": indice,

                "classe_real": classe_real,

                "modelo": nome_modelo,

                "classe_prevista": classe_prevista,

                "confianca": round(
                    confianca,
                    4
                ),

                "resultado": resultado

            })

            print(
                f"{nome_modelo}: "
                f"{classe_prevista} "
                f"({confianca:.4f}) - "
                f"{resultado.upper()}"
            )

    # -----------------------------------------------------
    # 5. GERAR RELATÓRIO CSV
    # -----------------------------------------------------

    caminho_csv = (
        PASTA_SAIDA
        / "comparacao_grad_cam.csv"
    )

    with open(
        caminho_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as arquivo:

        campos = [
            "indice_imagem",
            "classe_real",
            "modelo",
            "classe_prevista",
            "confianca",
            "resultado"
        ]

        escritor = csv.DictWriter(
            arquivo,
            fieldnames=campos
        )

        escritor.writeheader()

        escritor.writerows(
            registros
        )


    # -----------------------------------------------------
    # 7. RESUMO FINAL
    # -----------------------------------------------------

    acertos = sum(
        r["resultado"] == "acerto"
        for r in registros
    )

    erros = len(registros) - acertos

    print("\n======================================")
    print("    COMPARAÇÃO GRAD-CAM CONCLUÍDA")
    print("======================================")

    print(
        "Imagens processadas:",
        len(indices_processar)
    )

    print(
        "Modelos analisados:",
        len(MODELOS)
    )

    print(
        "Mapas gerados:",
        len(registros)
    )

    print(
        "Previsões corretas:",
        acertos
    )

    print(
        "Previsões incorretas:",
        erros
    )

    print(
        "\nPasta dos resultados:",
        PASTA_SAIDA
    )

    print(
        "\nRelatório CSV:",
        caminho_csv
    )


    print("\nProcessamento finalizado!")


# =========================================================
# INICIAR PROGRAMA
# =========================================================

if __name__ == "__main__":

    main()
