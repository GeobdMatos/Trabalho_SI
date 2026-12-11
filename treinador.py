import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Caminhos relativos a ESTE arquivo (o main.py grava o features.csv na mesma pasta)
BASE_DIR = Path(__file__).resolve().parent



def grupo_da_imagem(nome):
    """Cópias e versões da mesma foto ('Cópia de x (1)', 'img52_jpg.rf.<código>') ficam no
    mesmo grupo, para não irem uma pro treino e outra pro teste (isso inflaria o resultado)."""
    n = Path(nome).stem.lower()
    n = re.sub(r"\.rf\..*$", "", n)          # variações geradas pelo Roboflow
    n = re.sub(r"^(cópia de |copia de )+", "", n)
    n = re.sub(r"(\(\d+\))+$", "", n).strip()  # sufixos (1), (2)
    return n


# Classe responsavel para treinar os modelos de classificacao e salvar o melhor modelo
class TreinadorModelos:
    def __init__(self, csv_path=BASE_DIR /"dados" / "features.csv"):
        self.csv_path = csv_path
        self.resultados = {}
        self.modelosTreinados = {}

    def carregarDados(self):
        if not Path(self.csv_path).is_file():
            raise SystemExit(f"CSV não encontrado: {self.csv_path}\nRode antes o main.py.")
        df = pd.read_csv(self.csv_path, sep=None, engine="python", encoding="utf-8-sig")
        df["classe"] = df["classe"].fillna("").astype(str).str.strip()
        sem_rotulo = int((df["classe"] == "").sum())
        df = df[df["classe"] != ""].reset_index(drop=True)
        if sem_rotulo:
            print(f"{sem_rotulo} imagens sem classe foram ignoradas.")

        contagem = df["classe"].value_counts()
        print("Imagens por classe:\n" + contagem.to_string() + "\n")
        if len(contagem) < 2 or contagem.min() < 5:
            raise SystemExit("Preencha a coluna 'classe' no features.csv (brasileiro, estrangeiro, "
                             "invalido): preciso de pelo menos 2 classes com 5+ imagens cada.")

        self.grupos = df["nome_arquivo"].map(grupo_da_imagem)
        self.colunas = [c for c in df.columns if c not in ("classe", "nome_arquivo")]
        self.X = df[self.colunas].apply(pd.to_numeric, errors="coerce").fillna(0)
        self.y = df["classe"]
        self.classes = sorted(self.y.unique())
        print(f"{len(df)} imagens, {self.grupos.nunique()} fotos distintas "
              f"(o resto são cópias/variações), {len(self.colunas)} features.\n")

    def treinarModelos(self):
        modelos = {
            "DecisionTree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
            "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
            "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
            "SVM": make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf", class_weight="balanced", random_state=42)),
        }
        # validação cruzada em 5 partes: cada imagem é prevista por um modelo que não a viu
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

        for nome, modelo in modelos.items():
            pred = cross_val_predict(modelo, self.X, self.y, cv=cv, groups=self.grupos)
            recalls = recall_score(self.y, pred, labels=self.classes, average=None, zero_division=0)
            self.resultados[nome] = {
                "acuracia": accuracy_score(self.y, pred),
                "precision": precision_score(self.y, pred, average="macro", zero_division=0),
                "recall": recall_score(self.y, pred, average="macro", zero_division=0),
                "f1": f1_score(self.y, pred, average="macro", zero_division=0),
                "recall_minimo": float(recalls.min()),
                "matriz": confusion_matrix(self.y, pred, labels=self.classes),
                "relatorio": classification_report(self.y, pred, digits=3, zero_division=0),
            }
            self.modelosTreinados[nome] = modelo

    def melhorModelo(self):
        # maior "menor recall entre as classes" (meta do desafio), desempate pelo F1
        r = self.resultados
        melhor = max(r, key=lambda n: (r[n]["recall_minimo"], r[n]["f1"]))
        return melhor, r[melhor]

    def iniciar(self):
        self.carregarDados()
        self.treinarModelos()

        print("=" * 60)
        print(f"{'modelo':>15} {'acurácia':>10} {'precision':>10} {'recall':>10} {'F1':>10} {'recall mín.':>10}")
        for nome, r in self.resultados.items():
            print(f"{nome:>15}{r['acuracia']:>10.3f}{r['precision']:>10.3f}{r['recall']:>10.3f}{r['f1']:>10.3f}{r['recall_minimo']:>10.3f}")

        melhor, r = self.melhorModelo()
        print("\n" + "=" * 60)
        print(f"Melhor modelo: {melhor}")
        print(f"Menor recall entre as classes: {r['recall_minimo']:.3f} ")
        print(r["relatorio"])
        print("Matriz de confusão (linhas = real, colunas = previsto):")
        print(pd.DataFrame(r["matriz"], index=self.classes, columns=self.classes).to_string())



if __name__ == "__main__":
    TreinadorModelos().iniciar()