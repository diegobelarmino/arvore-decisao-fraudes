"""Atributos derivados e pré-processamento.

Além das colunas originais, o modelo recebe o que um analista de fraude olha:
valor em relação ao saldo, saldo negativo, madrugada e fim de semana. O horário
bruto em timestamp precisa virar `hora` antes de entrar — árvore não compara datas.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ALVO = "Classe"
CATEGORICA = "Tipo de Transação"

NUMERICAS = [
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "hora",
    "dia_da_semana",
    "razao_valor_saldo",
    "saldo_negativo",
    "hora_madrugada",
    "fim_de_semana",
]

COLUNAS_ENTRADA = [
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "hora",
    "dia_da_semana",
    CATEGORICA,
]


def derivar(base: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta razão valor/saldo, saldo negativo, madrugada e fim de semana."""
    saida = base.copy()
    saida["razao_valor_saldo"] = saida["Valor da Transação"] / saida["Valor Anterior à Transação"]
    saida["saldo_negativo"] = (saida["Valor Após a Transação"] < 0).astype(int)
    saida["hora_madrugada"] = (saida["hora"] < 6).astype(int)
    saida["fim_de_semana"] = (saida["dia_da_semana"] >= 5).astype(int)
    return saida


def construir_preprocessador() -> ColumnTransformer:
    """Numéricas passam direto; tipo vira one-hot com o primeiro nível como referência.

    Árvore não precisa de padronização: ela compara pontos de corte, não distâncias.
    """
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERICAS),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                [CATEGORICA],
            ),
        ]
    )


def construir_pipeline(modelo) -> Pipeline:
    """Pré-processamento + classificador."""
    return Pipeline(steps=[("preprocessamento", construir_preprocessador()), ("modelo", modelo)])


def matriz(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """X (com derivadas) e y."""
    completa = derivar(base)
    return completa[
        COLUNAS_ENTRADA + ["razao_valor_saldo", "saldo_negativo", "hora_madrugada", "fim_de_semana"]
    ], completa[ALVO]


def nomes_das_features(preprocessador: ColumnTransformer) -> list[str]:
    return list(preprocessador.get_feature_names_out())
