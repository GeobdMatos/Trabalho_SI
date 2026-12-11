import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (224, 224)
NUM_CLASSES = 3

# Aumento de dados: ativo somente durante o treinamento
def criar_data_augmentation():

    return tf.keras.Sequential([
        layers.RandomRotation(0.02),
        layers.RandomZoom(0.10),
        layers.RandomTranslation(
            height_factor=0.04,
            width_factor=0.04
        ),
        layers.RandomContrast(0.10)
    ], name="data_augmentation")


def criar_mobilenet():

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    entrada = layers.Input(shape=(*IMG_SIZE, 3))

    # Aumento de dados
    x = criar_data_augmentation()(entrada)

    # Pré-processamento da MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    saida = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classificador"
    )(x)

    modelo = models.Model(
        inputs=entrada,
        outputs=saida,
        name="MobileNetV2"
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return modelo, base_model


def criar_efficientnet():

    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    entrada = layers.Input(shape=(*IMG_SIZE, 3))

    # Aumento de dados
    x = criar_data_augmentation()(entrada)

    # EfficientNetB0 possui pré-processamento interno
    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    saida = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classificador"
    )(x)

    modelo = models.Model(
        inputs=entrada,
        outputs=saida,
        name="EfficientNetB0"
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return modelo, base_model


if __name__ == "__main__":

    print("\nCriando MobileNetV2...")
    mobilenet, base_mobilenet = criar_mobilenet()

    print("\nCriando EfficientNetB0...")
    efficientnet, base_efficientnet = criar_efficientnet()

    print("\n===== MOBILE NET V2 =====")
    mobilenet.summary()

    print("\n===== EFFICIENTNET B0 =====")
    efficientnet.summary()

    print("\nModelos criados com sucesso!")
