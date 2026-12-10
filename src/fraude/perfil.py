"""Perfil da base: balanceamento, distribuições por classe e taxas por grupo."""

from __future__ import annotations

import pandas as pd

from .dados import ALVO

NUMERICAS = [
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "hora",
    "dia_da_semana",
]

DIAS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]


def balanceamento(base: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada classe."""
    contagem = base[ALVO].value_counts().sort_index()
    total = len(base)
    return pd.DataFrame(
        {
            "classe": contagem.index,
            "transacoes": contagem.to_numpy(),
            "proporcao": (contagem / total).to_numpy(),
        }
    ).reset_index(drop=True)


def descritivas_por_classe(base: pd.DataFrame) -> pd.DataFrame:
    """Média de cada numérica em cada classe, com a diferença relativa."""
    grupo = base.groupby(ALVO)[NUMERICAS]
    tabela = pd.concat(
        {"media_legitima": grupo.mean().loc[0], "media_fraude": grupo.mean().loc[1]},
        axis=1,
    )
    tabela["diferenca_relativa"] = (tabela["media_fraude"] - tabela["media_legitima"]) / tabela[
        "media_legitima"
    ]
    return tabela


def taxa_por(base: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Taxa de fraude por categoria de uma coluna."""
    grupo = base.groupby(coluna)[ALVO].agg(["count", "sum", "mean"])
    return grupo.rename(
        columns={"count": "transacoes", "sum": "fraudes", "mean": "taxa"}
    ).sort_values("taxa", ascending=False)


def taxa_por_hora(base: pd.DataFrame) -> pd.DataFrame:
    """Taxa de fraude por hora do dia (0 a 23)."""
    return taxa_por(base, "hora").sort_index()


def taxa_por_dia(base: pd.DataFrame) -> pd.DataFrame:
    """Taxa de fraude por dia da semana, com rótulo legível."""
    tabela = taxa_por(base, "dia_da_semana").sort_index()
    tabela.index = [DIAS[int(indice)] if 0 <= int(indice) <= 6 else "?" for indice in tabela.index]
    return tabela


def correlacoes(base: pd.DataFrame) -> pd.Series:
    """Correlação de Pearson de cada numérica com a classe."""
    colunas = NUMERICAS + [ALVO]
    return (
        base[colunas]
        .corr()[ALVO]
        .drop(ALVO)
        .sort_values(key=lambda serie: serie.abs(), ascending=False)
    )
