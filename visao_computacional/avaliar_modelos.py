from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from carregar_dataset import preparar_dataset


# Caminhos
BASE_DIR = Path(__file__).resolve().parents[1]

PASTA_MODELOS = BASE_DIR / "modelos"
PASTA_RESULTADOS = BASE_DIR / "resultados"

PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "passaporte_br",
    "estrangeiro",
    "nao_passaporte"
]

MODELOS = {
    "MobileNetV2_transfer": PASTA_MODELOS / "MobileNetV2_transfer.keras",
    "EfficientNetB0_transfer": PASTA_MODELOS / "EfficientNetB0_transfer.keras",
}


def obter_rotulos(dataset):

    rotulos = []

    for _, y in dataset:
        rotulos.extend(y.numpy())

    return np.array(rotulos)


def avaliar_modelo(nome, caminho, teste, y_real):

    print("\n" + "=" * 60)
    print(f"AVALIANDO: {nome}")
    print("=" * 60)

    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {caminho}"
        )

    modelo = tf.keras.models.load_model(caminho)

    # Previsões
    probabilidades = modelo.predict(teste, verbose=1)

    y_previsto = np.argmax(probabilidades, axis=1)

    # Métricas gerais
    acuracia = accuracy_score(y_real, y_previsto)

    precisao, recall, f1, _ = (
        precision_recall_fscore_support(
            y_real,
            y_previsto,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    precisao_macro = precisao.mean()
    recall_macro = recall.mean()
    f1_macro = f1.mean()

    recall_minimo = recall.min()

    # Matriz de confusão
    matriz = confusion_matrix(
        y_real,
        y_previsto,
        labels=[0, 1, 2]
    )

    print(f"\nAcurácia: {acuracia:.4f}")
    print(f"Precision macro: {precisao_macro:.4f}")
    print(f"Recall macro: {recall_macro:.4f}")
    print(f"F1 macro: {f1_macro:.4f}")
    print(f"Menor Recall: {recall_minimo:.4f}")

    print("\nRelatório por classe:")

    print(
        classification_report(
            y_real,
            y_previsto,
            labels=[0, 1, 2],
            target_names=CLASSES,
            zero_division=0
        )
    )

    print("Matriz de confusão:")
    print(matriz)

    # Salvar relatório
    relatorio = classification_report(
        y_real,
        y_previsto,
        labels=[0, 1, 2],
        target_names=CLASSES,
        zero_division=0
    )

    with open(
        PASTA_RESULTADOS / f"{nome}_relatorio.txt",
        "w",
        encoding="utf-8"
    ) as arquivo:
        arquivo.write(relatorio)

    # Salvar matriz
    pd.DataFrame(
        matriz,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        PASTA_RESULTADOS / f"{nome}_matriz_confusao.csv",
        encoding="utf-8-sig"
    )

    return {
        "modelo": nome,
        "acuracia": acuracia,
        "precision_macro": precisao_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "recall_brasileiro": recall[0],
        "recall_estrangeiro": recall[1],
        "recall_invalido": recall[2],
        "recall_minimo": recall_minimo
    }


def main():

    print("\nCARREGANDO DATASET...")

    _, _, teste = preparar_dataset()

    y_real = obter_rotulos(teste)

    print("\nQuantidade de imagens de teste:", len(y_real))
    print("Ordem das classes:", CLASSES)

    resultados = []

    for nome, caminho in MODELOS.items():

        resultado = avaliar_modelo(
            nome,
            caminho,
            teste,
            y_real
        )

        resultados.append(resultado)

    # Comparação final
    tabela = pd.DataFrame(resultados)

    tabela = tabela.sort_values(
        by=["recall_minimo", "f1_macro"],
        ascending=False
    )

    tabela.to_csv(
        PASTA_RESULTADOS / "comparacao_modelos.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("COMPARAÇÃO FINAL DOS MODELOS")
    print("=" * 70)

    print(tabela.to_string(index=False))

    melhor = tabela.iloc[0]

    print("\nMelhor modelo pelo critério de Recall mínimo:")
    print(melhor["modelo"])

    print(
        f"Menor Recall: {melhor['recall_minimo']:.4f}"
    )

    print("\nResultados salvos em:", PASTA_RESULTADOS)


if __name__ == "__main__":
    main()
