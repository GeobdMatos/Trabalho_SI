
from pathlib import Path
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from carregar_dataset import preparar_dataset
from modelos import criar_mobilenet, criar_efficientnet


# ==========================================
# CONFIGURAÇÕES
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

PASTA_MODELOS = BASE_DIR / "modelos"
PASTA_RESULTADOS = BASE_DIR / "resultados"

PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "passaporte_br",
    "estrangeiro",
    "nao_passaporte"
]

EPOCAS_TRANSFER = 12
EPOCAS_FINE_TUNING = 8

BATCH_SIZE = 8


# ==========================================
# PESOS DAS CLASSES
# ==========================================

def calcular_pesos_classes(treino):

    contagens = np.zeros(len(CLASSES), dtype=int)

    for imagens, rotulos in treino:
        rotulos_np = rotulos.numpy()

        for classe in range(len(CLASSES)):
            contagens[classe] += np.sum(
                rotulos_np == classe
            )

    pesos = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASSES)),
        y=np.concatenate([
            np.full(contagens[i], i)
            for i in range(len(CLASSES))
        ])
    )

    pesos_dict = {
        i: float(pesos[i])
        for i in range(len(CLASSES))
    }

    print("\n===== PESOS DAS CLASSES =====")

    for i, classe in enumerate(CLASSES):
        print(f"{classe}: {pesos_dict[i]:.4f}")

    return pesos_dict


# ==========================================
# CALLBACKS
# ==========================================

def criar_callbacks(nome, fase):

    caminho = PASTA_MODELOS / f"{nome}_{fase}.keras"

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(caminho),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(PASTA_RESULTADOS / f"{nome}_{fase}.csv")
        )
    ]

    return callbacks


# ==========================================
# TREINAMENTO DE CADA MODELO
# ==========================================

def treinar_modelo(
    modelo,
    base_model,
    treino,
    validacao,
    pesos,
    nome,
    quantidade_camadas=20
):

    print("\n" + "=" * 55)
    print(f"INICIANDO {nome}")
    print("=" * 55)

    # --------------------------------------
    # FASE 1 - TRANSFER LEARNING
    # --------------------------------------

    print("\nFASE 1: TRANSFER LEARNING")

    historico_transfer = modelo.fit(
        treino,
        validation_data=validacao,
        epochs=EPOCAS_TRANSFER,
        class_weight=pesos,
        callbacks=criar_callbacks(
            nome,
            "transfer"
        )
    )
# ==========================================
# EXECUÇÃO PRINCIPAL
# ==========================================

def main():

    print("\n===== CARREGANDO DATASET =====")

    treino, validacao, teste = preparar_dataset()

    print("\nDataset carregado.")

    print("Lotes de treino:", len(treino))
    print("Lotes de validação:", len(validacao))
    print("Lotes de teste:", len(teste))

    pesos = calcular_pesos_classes(treino)

    # --------------------------------------
    # MOBILENETV2
    # --------------------------------------

    modelo_mobilenet, base_mobilenet = criar_mobilenet()

    treinar_modelo(
        modelo_mobilenet,
        base_mobilenet,
        treino,
        validacao,
        pesos,
        "MobileNetV2",
        quantidade_camadas=20
    )

    # --------------------------------------
    # EFFICIENTNETB0
    # --------------------------------------

    tf.keras.backend.clear_session()

    modelo_efficientnet, base_efficientnet = criar_efficientnet()

    treinar_modelo(
        modelo_efficientnet,
        base_efficientnet,
        treino,
        validacao,
        pesos,
        "EfficientNetB0",
        quantidade_camadas=20
    )

    print("\n===== TREINAMENTOS CONCLUÍDOS =====")
    print("Modelos salvos na pasta modelos.")
    print("Históricos salvos na pasta resultados.")


if __name__ == "__main__":
    main()
