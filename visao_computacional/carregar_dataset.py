
from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset_dividido"

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
SEMENTE = 42

CLASSES = [
    "passaporte_br",
    "estrangeiro",
    "nao_passaporte"
]


def carregar_dados(etapa, embaralhar=False):

    pasta = DATASET_DIR / etapa

    dataset = tf.keras.utils.image_dataset_from_directory(
        pasta,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEMENTE
    )

    return dataset


def preparar_dataset():

    treino = carregar_dados("treino", embaralhar=True)
    validacao = carregar_dados("validacao")
    teste = carregar_dados("teste")

    AUTOTUNE = tf.data.AUTOTUNE

    treino = treino.prefetch(buffer_size=AUTOTUNE)
    validacao = validacao.prefetch(buffer_size=AUTOTUNE)
    teste = teste.prefetch(buffer_size=AUTOTUNE)

    return treino, validacao, teste


if __name__ == "__main__":

    treino, validacao, teste = preparar_dataset()

    print("\n===== DATASET CARREGADO =====")
    print("Classes:", CLASSES)

    print("\nLotes de treinamento:", len(treino))
    print("Lotes de validação:", len(validacao))
    print("Lotes de teste:", len(teste))

    imagens, rotulos = next(iter(treino))

    print("\nFormato das imagens:", imagens.shape)
    print("Formato dos rótulos:", rotulos.shape)
    print("Tipo dos dados:", imagens.dtype)

    print("\nData Augmentation será aplicado dentro dos modelos.")
