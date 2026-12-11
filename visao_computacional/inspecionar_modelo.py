from pathlib import Path
import tensorflow as tf

# Caminho principal do projeto
BASE_DIR = Path(__file__).resolve().parents[1]

CAMINHO_MODELO = (
    BASE_DIR / "modelos" / "EfficientNetB0_transfer.keras"
)

print("Carregando modelo...")
modelo = tf.keras.models.load_model(CAMINHO_MODELO)

print("\n===== CAMADAS DO MODELO PRINCIPAL =====")

for camada in modelo.layers:
    print(camada.name, type(camada).__name__)

# Acessa a EfficientNetB0 dentro do modelo principal
base_model = modelo.get_layer("efficientnetb0")

print("\n===== CAMADAS CONVOLUCIONAIS DA EFFICIENTNETB0 =====")

camadas_conv = [
    camada
    for camada in base_model.layers
    if isinstance(camada, tf.keras.layers.Conv2D)
]

for camada in camadas_conv[-15:]:
    print(camada.name)

print("\nÚltima camada convolucional:")
print(camadas_conv[-1].name)
