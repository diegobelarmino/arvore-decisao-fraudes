"""Perfil da base: balanceamento, distribuições por classe e taxas por grupo."""

from __future__ import annotations

import pandas as pd

from .dados import ALVO

NUMERICAS = [
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "Horário da Transação",
]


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
    """Média e mediana das numéricas em cada classe, lado a lado."""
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


def taxa_por_faixa_de_hora(base: pd.DataFrame) -> pd.DataFrame:
    """Taxa de fraude por faixa horária."""
    faixas = pd.cut(
        base["Horário da Transação"],
        bins=[-1, 5, 11, 17, 23],
        labels=["madrugada (0-5)", "manhã (6-11)", "tarde (12-17)", "noite (18-23)"],
    )
    return taxa_por(base.assign(faixa=faixas), "faixa")


def correlacoes(base: pd.DataFrame) -> pd.Series:
    """Correlação de Pearson de cada numérica com a classe."""
    return (
        base[NUMERICAS + [ALVO]]
        .corr()[ALVO]
        .drop(ALVO)
        .sort_values(key=lambda serie: serie.abs(), ascending=False)
    )
