from pathlib import Path
from collections import defaultdict
from PIL import Image
from sklearn.model_selection import train_test_split
import hashlib
import shutil

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_ORIGINAL = BASE_DIR / "dados" / "dataset"
DATASET_DESTINO = BASE_DIR / "dataset_dividido"

CLASSES = {
    "brasileiro": "passaporte_br",
    "estrangeiro": "estrangeiro",
    "invalido": "nao_passaporte"
}

EXTENSOES = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

SEMENTE = 42


def imagem_valida(caminho):
    try:
        with Image.open(caminho) as imagem:
            imagem.verify()
        return True
    except Exception:
        return False


def calcular_hash(caminho):
    sha = hashlib.sha256()

    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(4096), b""):
            sha.update(bloco)

    return sha.hexdigest()


def analisar_imagens():

    imagens_por_classe = defaultdict(list)
    hashes_global = {}
    duplicatas = 0
    invalidas = 0
    conflitos = []

    print("\n===== ANALISANDO IMAGENS =====")

    for classe_original, classe_final in CLASSES.items():

        pasta = DATASET_ORIGINAL / classe_original

        if not pasta.exists():
            raise FileNotFoundError(
                f"Pasta não encontrada: {pasta}"
            )

        arquivos = sorted([
            arquivo for arquivo in pasta.rglob("*")
            if arquivo.is_file()
            and arquivo.suffix.lower() in EXTENSOES
        ])

        for arquivo in arquivos:

            if not imagem_valida(arquivo):
                invalidas += 1
                continue

            identificador = calcular_hash(arquivo)

            # Verifica se a imagem já apareceu em outra classe
            if identificador in hashes_global:

                classe_anterior = hashes_global[identificador]

                if classe_anterior != classe_final:
                    conflitos.append(
                        (arquivo.name, classe_anterior, classe_final)
                    )

                else:
                    duplicatas += 1

                continue

            hashes_global[identificador] = classe_final
            imagens_por_classe[classe_final].append(arquivo)

        print(
            f"{classe_final}: "
            f"{len(imagens_por_classe[classe_final])} imagens únicas"
        )

    if conflitos:
        print("\n===== CONFLITOS DE CLASSE =====")

        for nome, classe1, classe2 in conflitos:
            print(f"{nome}: {classe1} / {classe2}")

        raise ValueError(
            "Existem imagens iguais em classes diferentes. "
            "Revise os rótulos antes de continuar."
        )

    print("\nDuplicatas exatas removidas:", duplicatas)
    print("Imagens inválidas:", invalidas)

    for classe, imagens in imagens_por_classe.items():
        if len(imagens) < 4:
            raise ValueError(
                f"Quantidade insuficiente na classe {classe}: "
                f"{len(imagens)} imagens."
            )

    return imagens_por_classe


def dividir_dataset(imagens_por_classe):

    # Prepara todas as divisões antes de alterar a pasta de destino
    divisoes = {}

    for classe, imagens in imagens_por_classe.items():

        treino, restante = train_test_split(
            imagens,
            test_size=0.30,
            random_state=SEMENTE,
            shuffle=True
        )

        validacao, teste = train_test_split(
            restante,
            test_size=0.50,
            random_state=SEMENTE,
            shuffle=True
        )

        divisoes[classe] = {
            "treino": treino,
            "validacao": validacao,
            "teste": teste
        }

    # Reconstrói somente a pasta de destino
    if DATASET_DESTINO.exists():
        shutil.rmtree(DATASET_DESTINO)

    print("\n===== CRIANDO NOVA DIVISÃO =====")

    for classe, etapas in divisoes.items():

        for etapa, imagens in etapas.items():

            destino = DATASET_DESTINO / etapa / classe
            destino.mkdir(parents=True, exist_ok=True)

            for indice, origem in enumerate(imagens):

                nome = f"{indice:04d}_{origem.name}"

                shutil.copy2(
                    origem,
                    destino / nome
                )

            print(f"{classe} | {etapa}: {len(imagens)} imagens")

    print("\n===== PREPARAÇÃO CONCLUÍDA =====")
    print("Dataset salvo em:", DATASET_DESTINO)


def preparar_dataset():

    if not DATASET_ORIGINAL.exists():
        raise FileNotFoundError(
            f"Dataset original não encontrado: {DATASET_ORIGINAL}"
        )

    imagens = analisar_imagens()
    dividir_dataset(imagens)


if __name__ == "__main__":
    preparar_dataset()
