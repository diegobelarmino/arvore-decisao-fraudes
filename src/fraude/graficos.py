"""Figuras do relatório (backend Agg)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.tree import plot_tree

from .avaliacao import matriz

AZUL = "#1f4e79"
VERMELHO = "#b3392e"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def balanceamento(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    contagem = base["Classe"].value_counts().sort_index()
    fig, eixo = plt.subplots(figsize=(7, 4))
    barras = eixo.bar(
        ["Legítima (0)", "Fraude (1)"], contagem.to_numpy(), color=[AZUL, VERMELHO], width=0.5
    )
    eixo.bar_label(barras, fmt="%d", padding=4)
    eixo.set_title("Distribuição das classes (3% de fraude)")
    eixo.set_ylabel("Transações")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def distribuicoes_por_classe(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 3, figsize=(13, 4))
    legitima = base[base["Classe"] == 0]
    fraude = base[base["Classe"] == 1]

    eixos[0].hist(legitima["Valor da Transação"], bins=40, alpha=0.6, color=AZUL, density=True)
    eixos[0].hist(fraude["Valor da Transação"], bins=40, alpha=0.6, color=VERMELHO, density=True)
    eixos[0].set_xscale("log")
    eixos[0].set_title("Valor da transação (log)")
    eixos[0].legend(["legítima", "fraude"], frameon=False, fontsize=8)

    razao = base["Valor da Transação"] / base["Valor Anterior à Transação"]
    eixos[1].hist(razao[base["Classe"] == 0], bins=40, alpha=0.6, color=AZUL, density=True)
    eixos[1].hist(razao[base["Classe"] == 1], bins=40, alpha=0.6, color=VERMELHO, density=True)
    eixos[1].set_xlim(0, 2)
    eixos[1].set_title("Valor / saldo anterior")

    eixos[2].hist(legitima["hora"], bins=24, alpha=0.6, color=AZUL, density=True)
    eixos[2].hist(fraude["hora"], bins=24, alpha=0.6, color=VERMELHO, density=True)
    eixos[2].set_title("Horário da transação")

    for eixo in eixos:
        eixo.grid(axis="y", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def taxa_por_grupo(
    por_tipo: pd.DataFrame,
    por_hora: pd.DataFrame,
    por_dia: pd.DataFrame,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.2))

    eixos[0].bar(por_tipo.index, por_tipo["taxa"] * 100, color=VERMELHO, width=0.5)
    eixos[0].set_title("Taxa de fraude por tipo")
    eixos[0].set_ylabel("% de fraude")
    eixos[0].tick_params(axis="x", rotation=15)

    eixos[1].bar(por_hora.index.astype(int), por_hora["taxa"] * 100, color=VERMELHO, width=0.7)
    eixos[1].set_title("Taxa de fraude por hora")
    eixos[1].set_xlabel("hora do dia")
    eixos[1].set_xticks(range(0, 24, 4))

    eixos[2].bar(por_dia.index.astype(str), por_dia["taxa"] * 100, color=VERMELHO, width=0.5)
    eixos[2].set_title("Taxa de fraude por dia da semana")

    for eixo in eixos:
        eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def curvas(y_real: np.ndarray, probabilidade: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))

    fpr, tpr, _ = roc_curve(y_real, probabilidade)
    eixos[0].plot(fpr, tpr, color=AZUL, linewidth=2)
    eixos[0].plot([0, 1], [0, 1], ":", color=CINZA)
    eixos[0].set_title("Curva ROC")
    eixos[0].set_xlabel("Falsos positivos")
    eixos[0].set_ylabel("Verdadeiros positivos (sensibilidade)")

    precisao, revocacao, _ = precision_recall_curve(y_real, probabilidade)
    eixos[1].plot(revocacao, precisao, color=VERMELHO, linewidth=2)
    eixos[1].set_title("Curva precisão-revocação")
    eixos[1].set_xlabel("Revocação (sensibilidade)")
    eixos[1].set_ylabel("Precisão")

    for eixo in eixos:
        eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def limiar_e_custo(tabela: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))

    eixos[0].plot(
        tabela["limiar"], tabela["sensibilidade"], "o-", label="sensibilidade", color=VERMELHO
    )
    eixos[0].plot(
        tabela["limiar"], tabela["especificidade"], "o-", label="especificidade", color=AZUL
    )
    eixos[0].plot(tabela["limiar"], tabela["precisao"], "o-", label="precisão", color=CINZA)
    eixos[0].set_title("Métricas por limiar de decisão")
    eixos[0].set_xlabel("Limiar")
    eixos[0].set_ylabel("Proporção")
    eixos[0].legend(frameon=False)
    eixos[0].grid(linestyle=":", alpha=0.6)

    eixo_custo = eixos[1]
    eixo_custo.plot(tabela["limiar"], tabela["custo_total"], "o-", color=VERMELHO)
    melhor = tabela.loc[tabela["custo_total"].idxmin()]
    eixo_custo.scatter([melhor["limiar"]], [melhor["custo_total"]], s=90, color=AZUL, zorder=5)
    eixo_custo.annotate(
        f"melhor: {melhor['limiar']:.2f}",
        (melhor["limiar"], melhor["custo_total"]),
        textcoords="offset points",
        xytext=(8, 10),
        fontsize=9,
    )
    eixo_custo.set_title("Custo total por limiar (FN R$ 1.000 · FP R$ 15)")
    eixo_custo.set_xlabel("Limiar")
    eixo_custo.set_ylabel("Custo (R$)")
    eixo_custo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def matriz_de_confusao(
    y_real: np.ndarray,
    probabilidade: np.ndarray,
    limiar: float,
    destino: Path,
) -> Path:
    _estilo()
    valores = matriz(y_real, probabilidade, limiar)
    fig, eixo = plt.subplots(figsize=(5.8, 5))
    eixo.imshow(valores, cmap="Blues")
    nomes = ["Legítima", "Fraude"]
    eixo.set_xticks([0, 1])
    eixo.set_yticks([0, 1])
    eixo.set_xticklabels(nomes)
    eixo.set_yticklabels(nomes)
    eixo.set_xlabel("Previsto")
    eixo.set_ylabel("Real")
    for i in range(2):
        for j in range(2):
            eixo.text(
                j,
                i,
                f"{valores[i, j]:,}".replace(",", "."),
                ha="center",
                va="center",
                fontsize=13,
                color="#1b1b1b",
            )
    eixo.set_title(f"Matriz de confusão (limiar {limiar:.2f})")
    return _salvar(fig, destino)


def arvore(modelo, nomes: list[str], destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(16, 8))
    plot_tree(
        modelo.named_steps["modelo"],
        feature_names=nomes,
        class_names=["legítima", "fraude"],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=eixo,
    )
    eixo.set_title("Árvore de decisão (profundidade limitada)")
    return _salvar(fig, destino)


def importancia(serie: pd.Series, destino: Path) -> Path:
    _estilo()
    ordenada = serie.sort_values()
    fig, eixo = plt.subplots(figsize=(9, 4.8))
    eixo.barh(ordenada.index, ordenada.to_numpy(), color=AZUL)
    eixo.set_title("Importância das features (redução de impureza)")
    eixo.set_xlabel("Importância")
    eixo.grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    por_tipo: pd.DataFrame,
    por_hora: pd.DataFrame,
    por_dia: pd.DataFrame,
    y_teste: np.ndarray,
    probabilidade: np.ndarray,
    tabela_limiares: pd.DataFrame,
    limiar: float,
    modelo,
    nomes: list[str],
    importancias: pd.Series,
    pasta: Path,
) -> dict[str, Path]:
    pasta = Path(pasta)
    return {
        "balanceamento": balanceamento(base, pasta / "balanceamento.png"),
        "distribuicoes": distribuicoes_por_classe(base, pasta / "distribuicoes.png"),
        "taxas": taxa_por_grupo(por_tipo, por_hora, por_dia, pasta / "taxas_por_grupo.png"),
        "curvas": curvas(y_teste, probabilidade, pasta / "curvas.png"),
        "limiar": limiar_e_custo(tabela_limiares, pasta / "limiar_e_custo.png"),
        "matriz": matriz_de_confusao(y_teste, probabilidade, limiar, pasta / "matriz_confusao.png"),
        "arvore": arvore(modelo, nomes, pasta / "arvore.png"),
        "importancia": importancia(importancias, pasta / "importancia.png"),
    }
