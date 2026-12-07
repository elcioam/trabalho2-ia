"""Figuras do relatório em PDF, com rótulos em português, a partir dos resultados salvos.

Não reavalia modelos no teste nem roda otimizadores: lê os CSVs do repositório.
A árvore é reajustada no treino com a configuração congelada (determinística).
As figuras são geradas no tamanho final da página do modelo SBC (5,9 in para a
largura do texto e 2,85 in para meia largura), com fonte de 8 a 9 pt. Uso: python -m src.report_figures
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.supervised.data import CLASSES, FEATURES, TARGET
from src.supervised.prepare import load_training_split

OUT = Path("results/figures/relatorio")
OUT.mkdir(parents=True, exist_ok=True)
PAGINA, COLUNA = 5.9, 2.85  # largura do texto e meia largura no modelo SBC
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})


def numero(v, _=None):
    """Vírgula decimal e ponto de milhar, como no texto."""
    if abs(v) >= 1000 and float(v).is_integer():
        return f"{v:,.0f}".replace(",", ".")
    return f"{v:.10g}".replace(".", ",")


FORMATO = FuncFormatter(numero)


def formatar(*axes):
    for ax in axes:
        ax.xaxis.set_major_formatter(FORMATO)
        ax.yaxis.set_major_formatter(FORMATO)


NOMES = {"Area": "Área (mil px²)", "Perimeter": "Perímetro (px)", "Major_Axis_Length": "Eixo maior (px)",
         "Minor_Axis_Length": "Eixo menor (px)", "Eccentricity": "Excentricidade",
         "Convex_Area": "Área convexa (mil px²)", "Extent": "Ocupação"}
CURTO = {"Area": "Área", "Perimeter": "Perímetro", "Major_Axis_Length": "Eixo maior",
         "Minor_Axis_Length": "Eixo menor", "Eccentricity": "Excentricidade",
         "Convex_Area": "Área convexa", "Extent": "Ocupação"}
# Mesmas cores da árvore do scikit-learn: Cammeo laranja e Osmancik azul.
CORES = {"Cammeo": "#e58139", "Osmancik": "#399de5"}
MODELOS = {"tree": "Árvore", "knn": "KNN", "svm": "SVM", "random_forest": "Random Forest", "adaboost": "AdaBoost"}
METODOS = {"AG": "AG", "PSO": "PSO binário", "CLONALG": "CLONALG", "Aleatoria": "Busca aleatória"}
COR_MET = {"AG": "#1f77b4", "PSO": "#d62728", "CLONALG": "#2ca02c", "Aleatoria": "#7f7f7f"}
INST = {"I01-curto": "I01 (curto)", "I02-medio": "I02 (médio)", "I03-extenso": "I03 (extenso)"}

train = load_training_split()

# Histogramas por classe
fig, axes = plt.subplots(2, 4, figsize=(PAGINA, 2.65), layout="constrained")
for ax, col in zip(axes.flat, FEATURES):
    escala = 1000 if "Area" in col else 1  # áreas em milhares, para os rótulos não se sobreporem
    for v in CLASSES:
        ax.hist(train.loc[train[TARGET] == v, col] / escala, bins=30, alpha=0.6, color=CORES[v], label=v)
    ax.set(xlabel=NOMES[col], ylabel="Grãos")
    formatar(ax)
    ax.xaxis.set_major_locator(MaxNLocator(3))
axes.flat[-1].axis("off")
handles, labels = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].legend(handles, labels, loc="center", title="Variedade", fontsize=9)
fig.savefig(OUT / "hist_classes.png", dpi=300)
plt.close(fig)

# Correlação
corr = train[list(FEATURES)].corr()
fig, ax = plt.subplots(figsize=(COLUNA, 2.5), layout="constrained")
ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
rot = [CURTO[c] for c in FEATURES]
ax.set_xticks(range(7), rot, rotation=45, ha="right")
ax.set_yticks(range(7), rot)
for i in range(7):
    for j in range(7):
        r = corr.iloc[i, j]
        ax.text(j, i, f"{r:.2f}".replace(".", ","), ha="center", va="center", fontsize=6,
                color="white" if abs(r) > 0.6 else "black")
fig.savefig(OUT / "correlacoes.png", dpi=300)
plt.close(fig)

# Padronização: pontos com barra de erro (eixo truncado sem barras cheias)
esc = pd.read_csv("results/tables/p1_scaling.csv")
fig, ax = plt.subplots(figsize=(COLUNA, 2.5), layout="constrained")
for off, flag, rotulo, cor, marca in ((-0.08, False, "Sem padronização", "#7f7f7f", "o"),
                                      (0.08, True, "Com padronização", "black", "s")):
    linhas = esc[esc.standard_scaler == flag].set_index("family").loc[["knn", "svm_rbf"]]
    ax.errorbar(np.arange(2) + off, linhas.mean_f1_macro, yerr=linhas.std_f1_macro, fmt=marca,
                color=cor, capsize=3, label=rotulo)
ax.set_xticks([0, 1])
ax.set_xticklabels(["KNN\n(k = 5)", "SVM RBF\n(C = 1)"])
ax.set(xlim=(-0.5, 1.5), ylim=(0.85, 0.95), ylabel="F1 macro médio")
ax.yaxis.set_major_formatter(FORMATO)
ax.grid(alpha=0.3, axis="y")
ax.legend(loc="lower right")
fig.savefig(OUT / "padronizacao.png", dpi=300)
plt.close(fig)

# Matrizes de confusão
cm = pd.read_csv("results/tables/p1_confusion_matrices.csv")
fig, axes = plt.subplots(1, 5, figsize=(PAGINA, 1.75), layout="constrained")
for ax, (fam, nome) in zip(axes, MODELOS.items()):
    m = cm[cm.family == fam].contagem.to_numpy().reshape(2, 2)
    share = m / m.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Greys", vmin=0, vmax=1.3)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]}\n({100 * share[i, j]:.1f}%)".replace(".", ","), ha="center",
                    va="center", color="white" if share[i, j] > 0.5 else "black", fontsize=7)
    ax.set_xticks([0, 1], ["Cam.", "Osm."], fontsize=7)
    ax.set_yticks([0, 1], CLASSES if fam == "tree" else ["", ""], fontsize=7)
    ax.set_title(nome)
fig.supxlabel("Classe prevista", fontsize=9)
axes[0].set_ylabel("Classe real")
fig.savefig(OUT / "confusao.png", dpi=300)
plt.close(fig)

# Árvore escolhida (configuração congelada, reajustada no treino)
params = json.loads(Path("results/p1_protocolo_congelado.json").read_text(encoding="utf-8"))["winners"]["tree"]
tree = DecisionTreeClassifier(random_state=2028, **{k.replace("model__", ""): v for k, v in params.items()})
tree.fit(train[list(FEATURES)], train[TARGET])
fig, ax = plt.subplots(figsize=(PAGINA, 2.3), layout="constrained")
plot_tree(tree, feature_names=[CURTO[c] for c in FEATURES], class_names=list(tree.classes_), filled=True,
          impurity=False, label="none", rounded=True, fontsize=7, ax=ax)


def milhar(m):
    return f"{int(m.group(0)):,}".replace(",", ".")


for t in ax.texts:
    texto = {"True": "Sim", "False": "Não"}.get(t.get_text().strip(), t.get_text())
    texto = re.sub(r"(\d+)\.0\b", r"\1", texto)            # contagens inteiras
    texto = texto.replace("<=", "≤")
    texto = re.sub(r"(\d)\.(\d)", r"\1,\2", texto)          # vírgula decimal
    texto = re.sub(r"\[(\d+), (\d+)\]", r"[\1; \2]", texto)  # separador das contagens
    texto = re.sub(r"(?<![\d,])\d{4,}(?![\d,])", milhar, texto)  # ponto de milhar
    t.set_text(texto)
fig.savefig(OUT / "arvore.png", dpi=300)
plt.close(fig)

# Convergência
curvas = pd.read_csv("results/runs/final/curves.csv")
fig, axes = plt.subplots(1, 3, figsize=(PAGINA, 1.85), layout="constrained")
for ax, inst in zip(axes, INST):
    d = curvas[curvas.instance == inst]
    for alg in METODOS:
        piv = d[d.algorithm == alg].pivot(index="evaluations", columns="seed", values="best_feasible_J")
        ax.plot(piv.index, piv.median(axis=1), color=COR_MET[alg], label=METODOS[alg], lw=1.2)
        ax.fill_between(piv.index, piv.quantile(0.25, axis=1), piv.quantile(0.75, axis=1), color=COR_MET[alg], alpha=0.15)
    ax.set_title(INST[inst])
    ax.locator_params(axis="x", nbins=3)
    ax.grid(alpha=0.3)
    formatar(ax)
axes[0].set_ylabel(r"Melhor $J$ viável")
axes[1].legend(loc="upper right")
fig.supxlabel("Avaliações da função objetivo", fontsize=9)
fig.savefig(OUT / "convergencia.png", dpi=300)
plt.close(fig)

# Distribuição final
runs = pd.read_csv("results/runs/final/runs.csv")
fig, axes = plt.subplots(1, 3, figsize=(PAGINA, 1.8), layout="constrained")
for ax, inst in zip(axes, INST):
    d = runs[runs.instance == inst]
    vals = [d[d.algorithm == a].best_J for a in METODOS]
    ax.boxplot(vals, showfliers=False, medianprops={"color": "black"})
    for k, v in enumerate(vals, start=1):
        ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, s=6,
                   color=COR_MET[list(METODOS)[k - 1]], zorder=3)
    ax.set_xticks(range(1, 5), ["AG", "PSO", "CLONALG", "Aleat."], fontsize=7, rotation=30, ha="right",
                  rotation_mode="anchor")
    ax.set_title(INST[inst])
    ax.grid(alpha=0.3, axis="y")
    ax.yaxis.set_major_formatter(FORMATO)
    if inst == "I02-medio":
        ax.set_ylim(0.014, 0.016)
        ax.set_yticks([0.014, 0.015, 0.016])
axes[0].set_ylabel(r"Melhor $J$ viável final")
fig.savefig(OUT / "boxplots.png", dpi=300)
plt.close(fig)
print("figuras geradas em", OUT)
