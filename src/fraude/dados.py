"""Leitura do dataset oficial de transações (Banco SeguraMais).

O CSV vem do repositório `rocketseat-education/Desenvolvimento-de-IA`
(commit 1a49732), com 13.000 transações de 2022 a 2025 e ~11% de fraude.

O arquivo original usa nomes sem acento, `PIX` em maiúsculas e o horário como
timestamp completo. Aqui tudo é normalizado para um esquema único, com `hora` e
`dia_da_semana` derivados — sem isso, a coluna de horário não pode entrar no modelo.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd

CANONICAS = [
    "Cliente",
    "Tipo de Transação",
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "Horário da Transação",
    "Classe",
]

SAIDA = [
    "Cliente",
    "Tipo de Transação",
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "hora",
    "dia_da_semana",
    "ano",
    "Classe",
]

ALVO = "Classe"

TIPOS = ("Pix", "Saque", "Débito", "Crédito")

MAPA_DE_NOMES = {
    "cliente": "Cliente",
    "tipo de transacao": "Tipo de Transação",
    "valor da transacao": "Valor da Transação",
    "valor anterior a transacao": "Valor Anterior à Transação",
    "valor apos a transacao": "Valor Após a Transação",
    "horario da transacao": "Horário da Transação",
    "classe": "Classe",
}

MAPA_DE_TIPOS = {
    "pix": "Pix",
    "saque": "Saque",
    "debito": "Débito",
    "credito": "Crédito",
}


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def _sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize("NFKD", str(texto))
    return "".join(caractere for caractere in decomposto if not unicodedata.combining(caractere))


def _chave(texto: str) -> str:
    return " ".join(_sem_acento(texto).strip().lower().split())


def _normalizar_colunas(base: pd.DataFrame) -> pd.DataFrame:
    renomear = {}
    for coluna in base.columns:
        chave = _chave(coluna)
        if chave in MAPA_DE_NOMES:
            renomear[coluna] = MAPA_DE_NOMES[chave]
    base = base.rename(columns=renomear)

    faltando = [coluna for coluna in CANONICAS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")
    return base[CANONICAS]


def _normalizar_tipos(serie: pd.Series) -> pd.Series:
    return serie.map(lambda valor: MAPA_DE_TIPOS.get(_chave(valor), str(valor).strip()))


def _tempo(base: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Extrai hora, dia da semana e ano, aceitando timestamp ou hora numérica."""
    bruto = base["Horário da Transação"]
    datas = pd.to_datetime(bruto, errors="coerce")
    if datas.notna().all():
        return (
            datas.dt.hour.astype(int),
            datas.dt.day_of_week.astype(int),
            datas.dt.year.astype(int),
        )

    horas = pd.to_numeric(bruto, errors="coerce")
    if horas.isna().any():
        raise ErroDeDados("'Horário da Transação' não é data válida nem hora numérica.")
    vazio = pd.Series([-1] * len(base), index=base.index)
    return horas.astype(int), vazio, vazio


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê, normaliza e valida o CSV de transações."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = _normalizar_colunas(pd.read_csv(origem))
    base["Tipo de Transação"] = _normalizar_tipos(base["Tipo de Transação"])
    base["hora"], base["dia_da_semana"], base["ano"] = _tempo(base)

    numericas = [
        "Valor da Transação",
        "Valor Anterior à Transação",
        "Valor Após a Transação",
        "Classe",
    ]
    base[numericas] = base[numericas].apply(pd.to_numeric, errors="coerce")
    base = base[SAIDA]

    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, alvo inválido, valor negativo ou tipo desconhecido."""
    if base.isna().any().any():
        raise ErroDeDados("A base tem valores nulos.")
    if not set(base[ALVO].unique()) <= {0, 1}:
        raise ErroDeDados("A coluna Classe só pode ter 0 ou 1.")
    if (base["Valor da Transação"] <= 0).any():
        raise ErroDeDados("Valor da transação precisa ser positivo.")
    if not set(base["Tipo de Transação"].unique()) <= set(TIPOS):
        raise ErroDeDados("Tipo de transação desconhecido.")
    if base["hora"].min() < 0 or base["hora"].max() > 23:
        raise ErroDeDados("Hora precisa estar entre 0 e 23.")
    if len(base) < 100:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def taxa_de_fraude(base: pd.DataFrame) -> float:
    return float(base[ALVO].mean())


def periodo(base: pd.DataFrame) -> tuple[int, int] | None:
    """Ano inicial e final cobertos pela base, quando o CSV traz timestamp."""
    anos = base.loc[base["ano"] > 0, "ano"]
    if anos.empty:
        return None
    return int(anos.min()), int(anos.max())
