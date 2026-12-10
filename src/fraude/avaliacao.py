"""Métricas de classificação com foco no que o banco precisa decidir.

Acurácia não serve aqui: com 3% de fraude, um modelo que diz "nunca é fraude"
acerta 97% e é inútil. As métricas que importam são sensibilidade (quanto das
fraudes foi pego), especificidade (quanto do legítimo foi liberado) e o custo
dos dois tipos de erro.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)

CUSTO_FALSO_NEGATIVO = 1_000.0
CUSTO_FALSO_POSITIVO = 15.0


def metricas(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiar: float = 0.5,
) -> dict[str, float]:
    """Sensibilidade, especificidade, precisão, F1, acurácia balanceada e AUCs."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    if real.shape != prob.shape:
        raise ValueError("Real e probabilidade precisam ter o mesmo tamanho.")
    if not 0 <= limiar <= 1:
        raise ValueError("O limiar precisa estar entre 0 e 1.")

    previsto = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(real, previsto, labels=[0, 1]).ravel()

    sensibilidade = tp / (tp + fn) if tp + fn else 0.0
    especificidade = tn / (tn + fp) if tn + fp else 0.0

    return {
        "limiar": float(limiar),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "sensibilidade": float(sensibilidade),
        "especificidade": float(especificidade),
        "precisao": float(precision_score(real, previsto, zero_division=0)),
        "f1": float(f1_score(real, previsto, zero_division=0)),
        "acuracia_balanceada": float((sensibilidade + especificidade) / 2),
        "roc_auc": float(roc_auc_score(real, prob)),
        "pr_auc": float(average_precision_score(real, prob)),
    }


def custo(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiar: float = 0.5,
    custo_fn: float = CUSTO_FALSO_NEGATIVO,
    custo_fp: float = CUSTO_FALSO_POSITIVO,
) -> dict[str, float]:
    """Custo total e por transação, dado o preço de cada tipo de erro."""
    resultado = metricas(y_real, probabilidade, limiar)
    total = resultado["fn"] * custo_fn + resultado["fp"] * custo_fp
    return {
        "limiar": resultado["limiar"],
        "falsos_negativos": resultado["fn"],
        "falsos_positivos": resultado["fp"],
        "custo_total": float(total),
        "custo_por_transacao": float(total / len(np.asarray(y_real))),
    }


def tabela_limiares(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiares: Sequence[float] | None = None,
    custo_fn: float = CUSTO_FALSO_NEGATIVO,
    custo_fp: float = CUSTO_FALSO_POSITIVO,
) -> pd.DataFrame:
    """Sensibilidade, especificidade, precisão e custo para cada limiar."""
    if limiares is None:
        limiares = [round(valor, 2) for valor in np.arange(0.10, 0.96, 0.05)]

    linhas = []
    for limiar in limiares:
        if not 0 <= limiar <= 1:
            raise ValueError(f"Limiar inválido: {limiar}")
        base = metricas(y_real, probabilidade, limiar)
        despesa = custo(y_real, probabilidade, limiar, custo_fn, custo_fp)
        linhas.append(
            {
                "limiar": base["limiar"],
                "sensibilidade": base["sensibilidade"],
                "especificidade": base["especificidade"],
                "precisao": base["precisao"],
                "f1": base["f1"],
                "custo_total": despesa["custo_total"],
            }
        )
    return pd.DataFrame(linhas)


def melhor_limiar_por_custo(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    custo_fn: float = CUSTO_FALSO_NEGATIVO,
    custo_fp: float = CUSTO_FALSO_POSITIVO,
) -> dict[str, float]:
    """Limiar que minimiza o custo esperado, na grade de 0,05 em 0,05."""
    tabela = tabela_limiares(y_real, probabilidade, custo_fn=custo_fn, custo_fp=custo_fp)
    melhor = tabela.loc[tabela["custo_total"].idxmin()]
    return {
        "limiar": float(melhor["limiar"]),
        "custo_total": float(melhor["custo_total"]),
        "sensibilidade": float(melhor["sensibilidade"]),
        "especificidade": float(melhor["especificidade"]),
        "precisao": float(melhor["precisao"]),
    }


def limiar_por_capacidade(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    capacidade: float = 0.20,
) -> dict[str, float]:
    """Melhor limiar que respeita um teto de alertas (capacidade de revisão).

    Bancos não revisam 100% das transações: existe um time. Dado um teto de
    alertas, escolhe-se o ponto que maximiza a sensibilidade sem estourar a fila.
    O `lift` compara com escolher alertas ao acaso: 2,0× significa o dobro de
    fraudes para o mesmo volume de revisão.
    """
    if not 0 < capacidade <= 1:
        raise ValueError("A capacidade precisa estar entre 0 e 1.")

    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    candidatos = []
    for limiar in sorted(set(np.round(prob, 4))):
        alertas = float((prob >= limiar).mean())
        if 0 < alertas <= capacidade:
            base = metricas(real, prob, float(limiar))
            candidatos.append(
                {
                    **base,
                    "taxa_alertas": alertas,
                    "lift": float(base["sensibilidade"] / alertas),
                }
            )

    if not candidatos:
        return {
            "limiar": float("nan"),
            "taxa_alertas": 0.0,
            "sensibilidade": 0.0,
            "especificidade": 1.0,
            "precisao": 0.0,
            "lift": float("nan"),
        }
    return max(candidatos, key=lambda item: item["sensibilidade"])


def matriz(
    y_real: Sequence[int], probabilidade: Sequence[float], limiar: float = 0.5
) -> np.ndarray:
    """Matriz de confusão no formato [[tn, fp], [fn, tp]]."""
    real = np.asarray(y_real, dtype=int)
    previsto = (np.asarray(probabilidade, dtype=float) >= limiar).astype(int)
    return confusion_matrix(real, previsto, labels=[0, 1])
